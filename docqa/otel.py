"""OpenTelemetry export: the same runs and steps Runboard gets, as traces.

Turned on by pointing the standard variable at a receiver:

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318        # Jaeger, a Collector
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:3000/api/public/otel   # Langfuse

With it unset, or without the opentelemetry packages installed, nothing
here does anything. Authentication headers, timeouts and the service name
come from the other standard OTEL_* variables; this module adds none of
its own except the two below.

How runs map onto traces, following OpenTelemetry's conventions for
generative AI (which are still marked "development", so names may move):

    a run                 one trace; its root span is "docqa <operation>"
    a model call          span "chat <model>", gen_ai.operation.name = chat
    an embedding call     span "embeddings <model>"
    a search              span "retrieval <data source>"
    loading a file        span "execute_tool <tool>"
    any other step        a plain internal span with the step's name
    an eval case          event "gen_ai.evaluation.result" on the run's span
    a log line            event "log" on the span that was open

Token counts, model names, temperature and finish reasons use the
standard gen_ai.* attribute names. What has no standard name (the
outcome, eval failures, the Runboard run id) is under docqa.* and
runboard.*.

Content is off by default. Questions, prompts, retrieved text and
answers are personal or confidential often enough that the conventions
make recording them opt-in, and so does this:

    DOCQA_OTEL_CONTENT=1     also send prompts, answers and retrieved passages
    DOCQA_OTEL=0             turn the export off even if an endpoint is set
"""
from __future__ import annotations

import json
import logging
import os
import sys

_state = {"tracer": None, "tried": False, "provider": None}
MAX_CONTENT = 8000
DATA_SOURCE = "docqa-index"


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def capture_content() -> bool:
    return _flag("DOCQA_OTEL_CONTENT") or _flag("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")


def provider_name() -> str:
    """gen_ai.provider.name. The conventions list hosted providers only, so a
    local server gets a plain custom value."""
    return os.environ.get("DOCQA_OTEL_PROVIDER") or "ollama"


def wanted() -> bool:
    if os.environ.get("DOCQA_OTEL", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return bool(os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))


def use_exporter(exporter, batch: bool = False) -> None:
    """Sends spans to `exporter` from now on. Tests pass an in-memory one;
    `tracer()` passes the OTLP exporter. `None` turns the export off."""
    if _state["provider"] is not None:
        _state["provider"].shutdown()
    _state.update(tracer=None, provider=None, tried=True)
    if exporter is None:
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    # OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES override this default.
    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME") or "docqa"})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter))
    _state.update(provider=provider, tracer=provider.get_tracer("docqa"))


def endpoint() -> str:
    return (os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "")


def status() -> str:
    """One line for `docqa check`."""
    if not wanted():
        return "off (set OTEL_EXPORTER_OTLP_ENDPOINT to send traces)"
    try:
        import opentelemetry.exporter.otlp.proto.http.trace_exporter  # noqa: F401
    except ImportError:
        return "endpoint set, but the opentelemetry packages are not installed"
    return f"on -> {endpoint()}, content {'included' if capture_content() else 'left out'}"


def _reporting(exporter):
    """Wraps an exporter so a receiver that is down costs one plain line on
    the terminal instead of a stack of retry messages."""
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class Reporting(SpanExporter):
        told = False

        def export(self, spans):
            try:
                result = exporter.export(spans)
            except Exception:  # noqa: BLE001
                result = SpanExportResult.FAILURE
            if result is not SpanExportResult.SUCCESS and not Reporting.told:
                Reporting.told = True
                print(f"docqa: traces could not be sent to {endpoint()} (is the receiver running?). "
                      "Runboard reporting is not affected.", file=sys.stderr)
            return result

        def shutdown(self):
            exporter.shutdown()

        def force_flush(self, timeout_millis=30000):
            return exporter.force_flush(timeout_millis)

    return Reporting()


def tracer():
    """The tracer, or None when the export is off. Set up on first use."""
    if not _state["tried"]:
        _state["tried"] = True
        if wanted():
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                # The exporter logs every retry; _reporting says it once instead.
                logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
                # A receiver that is down should cost seconds, not the default ten.
                timeout = None if os.environ.get("OTEL_EXPORTER_OTLP_TIMEOUT") else 3
                use_exporter(_reporting(OTLPSpanExporter(timeout=timeout)), batch=True)
            except ImportError:
                print("docqa: OTEL_EXPORTER_OTLP_ENDPOINT is set but the opentelemetry packages are not "
                      "installed (run: uv sync); traces are not being sent.", file=sys.stderr)
    return _state["tracer"]


def flush() -> None:
    """Sends anything still queued. Called at the end of each run, so a short
    command doesn't exit with its trace unsent."""
    if _state["provider"] is not None:
        _state["provider"].force_flush(5000)


def clip(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_CONTENT else text[:MAX_CONTENT] + f"… [{len(text) - MAX_CONTENT} more characters]"


def plain(value):
    """An attribute value OpenTelemetry accepts: a number, text, a boolean,
    or a list of one of those. Anything else becomes JSON text."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return list(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def chat_messages(messages: list) -> tuple:
    """(system instructions, input messages) in the conventions' JSON shape."""
    system = [{"type": "text", "content": m.get("content") or ""} for m in messages if m.get("role") == "system"]
    rest = [{"role": m.get("role"), "parts": [{"type": "text", "content": m.get("content") or ""}]}
            for m in messages if m.get("role") != "system"]
    return system, rest


def documents(output) -> list:
    """Retrieved passages as [{"id", "score"}], from a step's output."""
    rows = output
    if isinstance(output, dict):
        rows = output.get("selected") or output.get("top") or []
    if not isinstance(rows, list):
        return []
    return [{"id": row["chunk"], "score": row.get("score")} for row in rows if isinstance(row, dict) and "chunk" in row]
