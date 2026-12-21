"""Finds out why a judge reply came back cut off.

Takes one judge request from the most recent judged eval in Runboard whose
reply was incomplete, sends it to the model server several ways, and saves
exactly what came back:

    uv run python tools/judge_probe.py            # writes eval/results/judge-probe.json

Nothing is changed. The file holds the request (sources and answer from the
sample corpus) and the raw responses, for reading or for sharing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docqa import config, judge  # noqa: E402
from docqa.llm import http_json  # noqa: E402


def cut_off_request():
    """(step name, messages) of the newest judge step whose output is not complete JSON."""
    for path in sorted(judge.runs_folder().glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        prompts = {e["id"]: e["text"] for e in events if e.get("kind") == "prompt"}
        for event in events:
            if event.get("kind") != "step" or not str(event.get("name", "")).startswith("judge "):
                continue
            output = event.get("output") or ""
            if not isinstance(output, str) or judge.parse(output).error:
                messages = [{"role": m["role"], "content": m.get("content") or prompts.get(m.get("prompt"), "")}
                            for m in event["request"]["messages"]]
                return f"{path.name}: {event['name']}", messages
    return None, None


def main() -> int:
    settings = config.load()
    name, messages = cut_off_request()
    if not messages:
        print("No cut-off judge reply found in", judge.runs_folder())
        return 1
    base = (settings.judge_base_url or settings.llm_base_url).rstrip("/")
    native = base[:-3] if base.endswith("/v1") else base
    common = {"model": settings.judge_model, "messages": messages, "temperature": 0, "max_tokens": 500, "stream": False}
    schema = judge.VERDICT_FORMAT["json_schema"]["schema"]
    tries = {
        "as the eval sends it": (f"{base}/chat/completions",
                                 {**common, "reasoning_effort": "none", "response_format": judge.VERDICT_FORMAT}),
        "without reasoning_effort": (f"{base}/chat/completions", {**common, "response_format": judge.VERDICT_FORMAT}),
        "without response_format": (f"{base}/chat/completions", {**common, "reasoning_effort": "none"}),
        "plain": (f"{base}/chat/completions", common),
        "ollama native, think off": (f"{native}/api/chat",
                                     {"model": settings.judge_model, "messages": messages, "stream": False, "think": False,
                                      "format": schema, "options": {"temperature": 0, "num_predict": 500}}),
        "ollama native, no think field": (f"{native}/api/chat",
                                          {"model": settings.judge_model, "messages": messages, "stream": False,
                                           "format": schema, "options": {"temperature": 0, "num_predict": 500}}),
    }
    results = {"request_from": name, "judge_model": settings.judge_model, "messages": messages, "responses": {}}
    for label, (url, body) in tries.items():
        try:
            data = http_json("POST", url, body, {"Authorization": f"Bearer {settings.api_key}"}, settings.timeout)
        except Exception as e:  # noqa: BLE001 - the error is the finding
            data = {"error": f"{type(e).__name__}: {e}"}
        results["responses"][label] = data
        message = ((data.get("choices") or [{}])[0].get("message") or data.get("message") or {})
        content = message.get("content") or ""
        others = {k: len(v) if isinstance(v, (str, list)) else v for k, v in message.items() if k not in ("content", "role")}
        whole = not judge.parse(content).error
        print(f"{label:32} {'complete' if whole else 'CUT OFF '}  {len(content):5} characters"
              + (f"   also returned: {others}" if others else "")
              + (f"   {data['error']}" if "error" in data else ""))
    out = config.ROOT / "eval" / "results" / "judge-probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
