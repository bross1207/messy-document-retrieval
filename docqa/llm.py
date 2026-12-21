"""Client for an OpenAI-compatible server (Ollama, llama.cpp, vLLM): chat and embeddings.

Standard library only. Every call reports itself to Runboard as a step when
a run is open: chat calls with the full request (so it can be replayed in
the Lab tab) and token counts, embedding calls with the number of texts.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from . import observe

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    """The server could not be reached or refused the request."""


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    stop_reason: str = ""
    raw: dict = field(default_factory=dict)


def http_json(method: str, url: str, payload=None, headers=None, timeout: float = 60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code} from {url}: {e.read().decode(errors='replace')[:400]}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"cannot reach {url}: {e.reason}") from e
    except TimeoutError as e:
        raise LLMError(f"timed out after {timeout}s calling {url}") from e


def strip_think(text: str) -> str:
    """Removes Qwen <think> blocks, including an unterminated one at the end."""
    text = _THINK_RE.sub("", text)
    if "<think>" in text:
        text = text[: text.index("<think>")]
    return text.strip()


def normalize(vector: list) -> list:
    """Scales a vector to length 1, so a dot product is the cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else list(vector)


class Client:
    def __init__(self, settings):
        self.s = settings

    def _headers(self):
        return {"Authorization": f"Bearer {self.s.api_key}"}

    def list_models(self, base_url: str = "") -> list:
        data = http_json("GET", f"{base_url or self.s.llm_base_url}/models", headers=self._headers(), timeout=10)
        return [m.get("id") for m in data.get("data", [])]

    # ---- chat ----------------------------------------------------------

    def chat(self, messages: list, label: str = "answer", shown: str = "", model: str = "",
             max_tokens: int = 0, response_format: dict | None = None) -> LLMResponse:
        """`shown` is what the Runboard step lists as its input (the question);
        the complete request is recorded separately for replay.

        `response_format`: an OpenAI-style response format, for example
        {"type": "json_schema", "json_schema": {...}}. A server that supports
        it (Ollama does) then cannot produce anything but JSON of that shape."""
        model = model or self.s.model
        max_tokens = max_tokens or self.s.max_output_tokens
        shown = shown or next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        with observe.step(label, "llm", input=shown, model=model, operation="chat") as step:
            # "none" turns the thinking phase off (Qwen 3.x, Gemma 4); models without one ignore the
            # field. Left out entirely, a thinking model decides for itself.
            effort = self.s.reasoning_effort or ("none" if self.s.no_think else None)
            step.record_request(messages, model=model, temperature=self.s.temperature, max_tokens=max_tokens,
                                reasoning_effort=effort, response_format=response_format)
            start = time.perf_counter()
            body = {"model": model, "messages": messages, "temperature": self.s.temperature,
                    "max_tokens": max_tokens, "stream": False}
            if effort:
                body["reasoning_effort"] = effort
            if response_format:
                body["response_format"] = response_format
            data = http_json("POST", f"{self.s.llm_base_url}/chat/completions", body, self._headers(), self.s.timeout)
            choice = (data.get("choices") or [{}])[0]
            usage = data.get("usage") or {}
            out = LLMResponse(
                text=strip_think((choice.get("message") or {}).get("content") or ""),
                model=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                latency_ms=round((time.perf_counter() - start) * 1000),
                stop_reason=choice.get("finish_reason") or "",
                raw=data,
            )
            step.output = out.text
            step.usage_from(data)
            if out.stop_reason == "length":
                observe.log("warn", f"{model} stopped at max_tokens={max_tokens}; the answer may be cut off")
            return out

    # ---- embeddings ----------------------------------------------------

    def embed(self, texts: list, kind: str = "document", batch: int = 32) -> list:
        """One unit-length vector per text. kind is "document" or "query":
        some models expect a different prefix for each (see config)."""
        prefix = self.s.embed_query_prefix if kind == "query" else self.s.embed_doc_prefix
        name = "embed query" if kind == "query" else f"embed {len(texts)} chunks"
        shown = texts[0] if kind == "query" else f"{len(texts)} texts"
        with observe.step(name, "llm", input=shown, model=self.s.embed_model, operation="embeddings") as step:
            vectors, tokens = [], 0
            for start in range(0, len(texts), batch):
                part = [prefix + t for t in texts[start:start + batch]]
                data = http_json("POST", f"{self.s.embed_base_url}/embeddings",
                                 {"model": self.s.embed_model, "input": part}, self._headers(), self.s.timeout)
                rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
                if len(rows) != len(part):
                    raise LLMError(f"{self.s.embed_model} returned {len(rows)} vectors for {len(part)} texts")
                vectors.extend(normalize(r["embedding"]) for r in rows)
                tokens += (data.get("usage") or {}).get("prompt_tokens", 0) or 0
            step.set_usage(tokens or None, None)
            step.output = {"vectors": len(vectors), "dimensions": len(vectors[0]) if vectors else 0}
            return vectors
