"""A stand-in model server, for trying the whole pipeline with no models installed.

    uv run python -m docqa --fake ingest
    uv run python -m docqa --fake ask "What torque for the yaw brake caliper bolts?"
    uv run python -m docqa --fake eval all

It speaks just enough of the OpenAI API for this project:
  /v1/embeddings         vectors made by hashing words (same words, similar vector)
  /v1/chat/completions   picks the source line sharing most words with the
                         question and returns it with its citation; or,
                         when the request is a judge's, a verdict made by
                         matching numbers and words

It understands nothing, so its eval scores say nothing about answer
quality. It exists to check the plumbing and to see what the Runboard
traces look like. The tests use it too.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIMS = 256
CHAT_MODEL, EMBED_MODEL, JUDGE_MODEL = "fake-chat", "fake-embed", "fake-judge"
_WORD = re.compile(r"[a-z0-9]+")
_COMMON = set("the a an of to is in on at for and or what how do does i be it that this with by are was "
              "when who which should many much long often go have after before".split())


def _words(text: str) -> list:
    return [w for w in _WORD.findall(text.lower()) if w not in _COMMON]


def embed(text: str) -> list:
    vector = [0.0] * DIMS
    for word in _words(text):
        digest = hashlib.md5(word.encode()).digest()
        vector[int.from_bytes(digest[:2], "big") % DIMS] += 1.0 if digest[2] % 2 else -1.0
    return vector


def reply(user_message: str) -> str:
    question = user_message.rsplit("Question:", 1)[-1]
    wanted = set(_words(question))
    best = (0, 0, "")
    for block in re.split(r"\n\n(?=\[\d+\] )", user_message.split("Question:")[0]):
        match = re.match(r"\[(\d+)\] ", block)
        if not match:
            continue
        for line in block.split("\n")[2:]:
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                overlap = len(wanted & set(_words(sentence)))
                if overlap > best[0]:
                    best = (overlap, int(match.group(1)), sentence.strip())
    if best[0] < 2:
        return "NOT_IN_DOCUMENTS\nThe sources do not cover this."
    return f"{best[2]} [{best[1]}]"


_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in _NUMBER.findall(re.sub(r"\[\d{1,2}\]", " ", text))}


def judge_reply(user_message: str) -> str:
    """A stand-in verdict. Grounded: every number in the answer is in a
    source it cites. Correct: the reference's numbers are in the answer, or
    with no numbers, most of its words are. It grades nothing a person
    would call judgment, so its agreement score means nothing."""
    def part(start, end):
        text = user_message.split(start, 1)[1] if start in user_message else ""
        return text.split(end, 1)[0] if end else text
    sources = part("Sources:\n\n", "\n\nAnswer to grade:")
    answer = part("Answer to grade:\n", "\n\nReference answer:")
    reference = part("Reference answer:", "").strip()
    cited = set(re.findall(r"\[(\d{1,2})\]", answer))
    blocks = {m.group(1): block for block in re.split(r"\n\n(?=\[\d+\] )", sources)
              if (m := re.match(r"\[(\d+)\] ", block))}
    cited_text = "\n".join(blocks.get(n, "") for n in cited)
    grounded = bool(cited) and _numbers(answer) <= _numbers(cited_text)
    verdict = {"grounded_reason": "every number in the answer is in a cited source" if grounded
               else "a number in the answer is not in a cited source, or nothing is cited",
               "grounded": "pass" if grounded else "fail"}
    if not reference or reference == "(none)":
        verdict.update(correct_reason="no reference answer", correct="n/a")
    else:
        wanted = _numbers(reference)
        if wanted:
            correct = wanted <= _numbers(answer)
        else:
            words = set(_words(reference))
            correct = len(words & set(_words(answer))) >= max(1, len(words) // 2)
        verdict.update(correct_reason="the reference's values are in the answer" if correct
                       else "the reference's values are not all in the answer", correct="pass" if correct else "fail")
    return json.dumps(verdict)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body: dict, status: int = 200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send({"data": [{"id": CHAT_MODEL}, {"id": EMBED_MODEL}, {"id": JUDGE_MODEL}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.endswith("/embeddings"):
            texts = body.get("input") or []
            texts = [texts] if isinstance(texts, str) else texts
            self._send({"data": [{"index": i, "embedding": embed(t)} for i, t in enumerate(texts)],
                        "usage": {"prompt_tokens": sum(len(t.split()) for t in texts)}})
        elif self.path.endswith("/chat/completions"):
            messages = body.get("messages") or []
            user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            judging = body.get("model") == JUDGE_MODEL
            text = judge_reply(user) if judging else reply(user)
            self._send({"model": JUDGE_MODEL if judging else CHAT_MODEL,
                        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": sum(len(m.get("content", "").split()) for m in messages),
                                  "completion_tokens": len(text.split())}})
        else:
            self._send({"error": "not found"}, 404)


def start(port: int = 0):
    """Starts the server on a background thread. Returns (server, base_url)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"
