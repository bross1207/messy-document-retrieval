"""Reporting: what every run and step did, sent to Runboard and, when an
endpoint is configured, to OpenTelemetry as well.

This is the only module that knows about either. The rest of the code
describes its work once:

    with observe.run("What torque...?", operation="ask", user="tech") as run:
        with observe.step("keyword search", "retrieval", input=query) as step:
            ...
            step.output = hits
        run.set_outcome("ANSWERED", "good")

and each backend gets it in its own terms: Runboard as lines in
~/.runboard/runs/<run id>.jsonl, OpenTelemetry as a trace (see otel.py for
the mapping). Changing or adding an observability tool means changing
this file and nothing else.

Three kinds of run show up:

  ingest   a step per file loaded, then clean, chunk, embed and index.
           Outcome INDEXED, or INDEXED_WITH_WARNINGS when something needs
           a person (a page with no text, a file that could not be read).
  ask      keyword search, vector search, fusion and filtering as
           retrieval steps, then the model call with its full request
           (replayable in Runboard's Lab tab), then the citation check.
           Outcome ANSWERED, NO_ANSWER or UNGROUNDED.
  eval     one run per `docqa eval ...` with a case per question.

Outside a run the calls do nothing. Reporting never raises and never
changes a result. DOCQA_RUNBOARD=0 turns Runboard off; OpenTelemetry is
off unless OTEL_EXPORTER_OTLP_ENDPOINT is set.
"""
from __future__ import annotations

import contextvars
import json
import os

from . import otel, runboard

SOLUTION = "docs-retrieval"


def solution() -> str:
    """The name runs are filed under in Runboard. DOCQA_RUNBOARD_SOLUTION
    changes it, which the practice drills use to keep a scratch copy's runs
    apart from the real project's (tools/exercise.py)."""
    return os.environ.get("DOCQA_RUNBOARD_SOLUTION", "").strip() or SOLUTION

# The open run and step, for the module-level helpers below.
_run = contextvars.ContextVar("docqa_run", default=None)
_step = contextvars.ContextVar("docqa_step", default=None)


def enabled() -> bool:
    return os.environ.get("DOCQA_RUNBOARD", "1").strip().lower() not in ("0", "false", "off", "no")


def _safely(action) -> None:
    """Telemetry must never break the work it describes."""
    try:
        action()
    except Exception:  # noqa: BLE001 - whatever a backend throws stays in here
        pass


class Run:
    """One run, reported to both backends. Use as a context manager."""

    def __init__(self, title: str, run_type: str, operation: str, attrs: dict):
        self.title, self.run_type, self.operation, self.attrs = title, run_type, operation, attrs
        self.rb = None
        self.span = None
        self._span_scope = None
        self._token = None
        self._ended = False

    @property
    def id(self):
        return self.rb.id if self.rb is not None else None

    def __enter__(self):
        attrs = dict(self.attrs)
        tracer = otel.tracer()
        if tracer is not None:
            def start():
                self._span_scope = tracer.start_as_current_span(f"docqa {self.operation}", end_on_exit=False)
                self.span = self._span_scope.__enter__()
                self.span.set_attribute("docqa.run.type", self.run_type)
                for key, value in self.attrs.items():
                    if value is not None:
                        self.span.set_attribute(f"docqa.{key}", otel.plain(value))
                if otel.capture_content():
                    self.span.set_attribute("docqa.run.title", otel.clip(self.title))
                # So a run in Runboard can be found in the tracing tool.
                attrs["trace_id"] = format(self.span.get_span_context().trace_id, "032x")
            _safely(start)
        self.rb = runboard.Run(solution(), run_type=self.run_type, title=self.title[:120], enabled=enabled(), **attrs)
        self.rb.__enter__()
        if self.span is not None:
            _safely(lambda: self.span.set_attribute("runboard.run_id", self.rb.id))
        self._token = _run.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _run.reset(self._token)
        if self.span is not None:
            def finish():
                if exc is not None and not self._ended:
                    self._fail(type(exc).__name__, str(exc))
                self.span.end()
                self._span_scope.__exit__(None, None, None)
                otel.flush()
            _safely(finish)
        return self.rb.__exit__(exc_type, exc, tb)

    def _fail(self, kind: str, message: str) -> None:
        from opentelemetry.trace import Status, StatusCode
        self.span.set_attribute("error.type", kind)
        self.span.set_status(Status(StatusCode.ERROR, message[:500]))

    def set_outcome(self, outcome: str, level=None) -> None:
        self.rb.set_outcome(outcome, level)
        if self.span is not None:
            def record():
                self.span.set_attribute("docqa.outcome", outcome)
                if level:
                    self.span.set_attribute("docqa.outcome_level", level)
            _safely(record)

    def end(self, status: str = "ok", error=None) -> None:
        self._ended = True
        self.rb.end(status, error)
        if self.span is not None and status == "error":
            _safely(lambda: self._fail("RunError", str(error or "error")))

    def log(self, level: str, message: str) -> None:
        self.rb.log(level, message)
        target = _step.get()
        span = target.span if target is not None and target.span is not None else self.span
        if span is not None:
            _safely(lambda: span.add_event("log", {"log.level": level, "log.message": str(message)[:2000]}))

    def metric(self, **values) -> None:
        self.rb.metric(**values)
        if self.span is not None:
            _safely(lambda: [self.span.set_attribute(f"docqa.metric.{k}", v) for k, v in values.items()])

    def eval_case(self, case, passed, score=None, input=None, expected=None, output=None, error=None,
                  tags=None, failures=None, **metrics) -> None:
        self.rb.eval_case(case, passed=passed, score=score, input=input, expected=expected, output=output,
                          error=error, tags=tags, failures=failures, **metrics)
        if self.span is not None:
            def record():
                attrs = {"gen_ai.evaluation.name": str(case),
                         "gen_ai.evaluation.score.label": "pass" if passed else "fail"}
                if score is not None:
                    attrs["gen_ai.evaluation.score.value"] = float(score)
                if failures:
                    attrs["docqa.eval.failures"] = [str(f) for f in failures]
                if tags:
                    attrs["docqa.eval.tags"] = [str(t) for t in tags]
                if error:
                    attrs["error.type"] = "EvalCaseError"
                if otel.capture_content():
                    for name, value in (("input", input), ("expected", expected), ("output", output)):
                        if value is not None:
                            attrs[f"docqa.eval.{name}"] = otel.clip(value)
                self.span.add_event("gen_ai.evaluation.result", attrs)
            _safely(record)


class Step:
    """One timed step, reported to both backends. Use as a context manager.
    `operation` says what kind of work it is, for OpenTelemetry's naming:
    "chat", "embeddings", or None to go by the step type."""

    def __init__(self, name, step_type, input, model, operation):
        self.name, self.step_type, self.input, self.model, self.operation = name, step_type, input, model, operation
        self.rb = runboard.step(name, step_type, input=input, model=model)
        self.rb_step = None
        self.span = None
        self._span_scope = None
        self._token = None
        self._output = None

    # ---- how the step is named and described in a trace ------------------

    def _otel_start(self, tracer):
        from opentelemetry.trace import SpanKind
        attrs = {"docqa.step.name": self.name, "docqa.step.type": self.step_type}
        kind = SpanKind.INTERNAL
        if self.step_type == "llm":
            operation = self.operation or "chat"
            name, kind = f"{operation} {self.model}", SpanKind.CLIENT
            attrs.update({"gen_ai.operation.name": operation, "gen_ai.provider.name": otel.provider_name(),
                          "gen_ai.request.model": self.model or "unknown"})
        elif self.step_type == "retrieval":
            source = {"keyword search": f"{otel.DATA_SOURCE}/keyword",
                      "vector search": f"{otel.DATA_SOURCE}/vector"}.get(self.name, otel.DATA_SOURCE)
            name = f"retrieval {source}"
            attrs.update({"gen_ai.operation.name": "retrieval", "gen_ai.data_source.id": source})
            if otel.capture_content() and self.input is not None:
                attrs["gen_ai.retrieval.query.text"] = otel.clip(self.input)
        elif self.step_type == "tool":
            tool = self.name.split(" ", 1)[0]
            name = f"execute_tool {tool}"
            attrs.update({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool})
        else:
            name = self.name
        if otel.capture_content() and self.input is not None and self.step_type not in ("llm", "retrieval"):
            attrs["docqa.step.input"] = otel.clip(self.input)
        self._span_scope = tracer.start_as_current_span(name, kind=kind, attributes=attrs, end_on_exit=False)
        self.span = self._span_scope.__enter__()

    def _otel_output(self):
        output = self._output
        if output is None:
            return
        if self.step_type == "retrieval":
            found = otel.documents(output)
            self.span.set_attribute("docqa.retrieval.returned", len(found))
            if otel.capture_content():
                self.span.set_attribute("gen_ai.retrieval.documents", json.dumps(found))
        elif self.operation == "embeddings" and isinstance(output, dict) and output.get("dimensions"):
            self.span.set_attribute("gen_ai.embeddings.dimension.count", int(output["dimensions"]))
        if not otel.capture_content():
            return
        if self.step_type == "llm" and self.operation != "embeddings":
            message = {"role": "assistant", "parts": [{"type": "text", "content": otel.clip(output)}]}
            self.span.set_attribute("gen_ai.output.messages", json.dumps([message], ensure_ascii=False))
        elif self.step_type != "llm":
            self.span.set_attribute("docqa.step.output", otel.clip(output))

    # ---- the context manager ---------------------------------------------

    def __enter__(self):
        tracer = otel.tracer() if _run.get() is not None else None
        if tracer is not None:
            _safely(lambda: self._otel_start(tracer))
        self.rb_step = self.rb.__enter__()
        self._token = _step.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _step.reset(self._token)
        if self.span is not None:
            def finish():
                self._otel_output()
                if exc is not None:
                    from opentelemetry.trace import Status, StatusCode
                    self.span.set_attribute("error.type", type(exc).__name__)
                    self.span.set_status(Status(StatusCode.ERROR, str(exc)[:500]))
                self.span.end()
                self._span_scope.__exit__(None, None, None)
            _safely(finish)
        return self.rb.__exit__(exc_type, exc, tb)

    # ---- what the code fills in ------------------------------------------

    @property
    def output(self):
        return self._output

    @output.setter
    def output(self, value):
        self._output = value
        self.rb_step.output = value

    def record_request(self, messages, model=None, **params):
        """The whole request: kept for replay in Runboard; its settings (and,
        if content capture is on, its messages) go on the span."""
        self.rb_step.record_request(messages, model=model, **params)
        if self.span is None:
            return

        def record():
            for key, attr in (("temperature", "gen_ai.request.temperature"), ("max_tokens", "gen_ai.request.max_tokens")):
                if params.get(key) is not None:
                    self.span.set_attribute(attr, params[key])
            if otel.capture_content():
                system, rest = otel.chat_messages(messages)
                if system:
                    self.span.set_attribute("gen_ai.system_instructions", otel.clip(system))
                self.span.set_attribute("gen_ai.input.messages", otel.clip(rest))
        _safely(record)

    def set_usage(self, input_tokens=None, output_tokens=None, **more):
        self.rb_step.set_usage(input_tokens, output_tokens, **more)
        if self.span is not None:
            def record():
                if input_tokens is not None:
                    self.span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
                if output_tokens is not None:
                    self.span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
            _safely(record)

    def usage_from(self, response: dict):
        """Token counts from an OpenAI-style response, plus why it stopped."""
        self.rb_step.usage_from(response)
        if self.span is None or not isinstance(response, dict):
            return

        def record():
            usage = response.get("usage") or {}
            if usage.get("prompt_tokens") is not None:
                self.span.set_attribute("gen_ai.usage.input_tokens", int(usage["prompt_tokens"]))
            if usage.get("completion_tokens") is not None:
                self.span.set_attribute("gen_ai.usage.output_tokens", int(usage["completion_tokens"]))
            if response.get("model"):
                self.span.set_attribute("gen_ai.response.model", str(response["model"]))
            reasons = [c.get("finish_reason") for c in response.get("choices") or [] if c.get("finish_reason")]
            if reasons:
                self.span.set_attribute("gen_ai.response.finish_reasons", reasons)
        _safely(record)


def run(title: str, run_type: str = "agent", operation: str = "", **attrs) -> Run:
    """`with observe.run("...", operation="ask") as run:` ends as ok, or as
    an error if the block raises. `operation` is a short fixed word for
    what kind of run this is; it names the trace."""
    return Run(title, run_type, operation or run_type, attrs)


def step(name: str, step_type: str = "other", input=None, model=None, operation=None) -> Step:
    """A timed step in the open run. Steps opened inside it become its children."""
    return Step(name, step_type, input, model, operation)


def log(level: str, message: str) -> None:
    current = _run.get()
    if current is not None:
        current.log(level, message)


def metric(**values) -> None:
    values = {k: v for k, v in values.items() if v is not None}
    current = _run.get()
    if values and current is not None:
        current.metric(**values)


def set_outcome(outcome: str, level=None) -> None:
    current = _run.get()
    if current is not None:
        current.set_outcome(outcome, level)


def hits_summary(hits, limit: int = 10) -> list:
    """What a retrieval step shows: rank, score, where the text came from, and its first words."""
    out = []
    for rank, hit in enumerate(hits[:limit], 1):
        row = {"rank": rank, "score": round(hit.score, 4), "doc": hit.chunk.doc_id, "chunk": hit.chunk.id}
        if hit.chunk.section:
            row["section"] = hit.chunk.section
        if hit.note:
            row["note"] = hit.note
        row["text"] = hit.chunk.text[:160]
        out.append(row)
    return out


# How each result reads in Runboard: the dot color, and whether the run is
# listed under "needs attention". A question the documents can't answer is
# a normal result, so NO_ANSWER carries no level.
ASK_LEVELS = {"ANSWERED": "good", "NO_ANSWER": None, "UNGROUNDED": "warn"}
