# Vendored from ~/dev/runboard/emitters/python/runboard.py (event format v1, see its SPEC.md).
# To update: copy that file over this one and keep these two lines.
"""Runboard event emitter for Python. No dependencies. See SPEC.md.

    import runboard
    from runboard import Run

    with Run("my-agent", title="Summarize inbox", model="qwen3-coder"):
        answer = plan(prompt)

    @runboard.step("plan", "llm")                 # any function, anywhere
    def plan(prompt):
        ...

    def search(query):
        with runboard.step("search", "tool", input=query) as step:   # or a block
            step.output = results = lookup(query)
        runboard.log("warn", "No due date found")
        return results

While a `with Run(...)` block is open, `runboard.step`, `runboard.log`,
`runboard.metric` and `runboard.set_outcome` report to it from any function,
with no need to pass the run around. Steps opened inside a step become its
children. Outside a run they do nothing, so instrumented code still works.

Model calls:

    with runboard.step("answer", "llm", input=prompt, model="qwen3.8:27b") as step:
        response = client.chat(...)
        step.output = response.text
        step.usage_from(response)       # token counts from an Ollama/OpenAI/Anthropic response
        step.record_request(messages, temperature=0)   # the full request, to replay it in Runboard's Lab
    # when streaming, call step.first_token() as the first chunk arrives

Eval runs:

    with Run("my-agent", run_type="eval", title="Refund policy suite",
             dataset="refunds-v2", model="qwen3-coder") as run:
        run.eval_case("refund-01", passed=True, score=0.9, input=q, expected=a, output=got)
        run.eval_case("refund-02", passed=False, input=q, expected=a, output=got,
                      failures=["wrong amount"])     # what was wrong, for grouping

Each run records the host, process id and git commit it ran on. A run still
open when the program exits is ended as an error. Reporting never raises: if
the events folder can't be written, calls do nothing.
"""

import atexit
import contextvars
import functools
import inspect
import json
import os
import secrets
import socket
import subprocess
import threading
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path

VERSION = 1
EMITTER = "python/3"
MAX_TEXT = 16_000
MAX_REQUEST_TEXT = 200_000   # a recorded request is kept whole up to this, so it can be replayed
SHARED_PROMPT_MIN = 400      # system prompts at least this long are written once per run

_current_run = contextvars.ContextVar("runboard_run", default=None)
_current_step = contextvars.ContextVar("runboard_step", default=None)
_open_runs = weakref.WeakSet()
_environment = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _text(value):
    """Strings are cut to MAX_TEXT; other JSON values pass through unchanged."""
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "…[truncated]"
    return value


def _get(obj, key):
    """A field of a response that may be a dict or an object."""
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _environment_attrs() -> dict:
    """Where this process is running. Worked out once, then reused."""
    global _environment
    if _environment is None:
        attrs = {"emitter": EMITTER, "pid": os.getpid()}
        try:
            attrs["host"] = socket.gethostname()
        except OSError:
            pass
        try:
            sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True, timeout=2).stdout.strip()
            if sha:
                dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                       capture_output=True, text=True, timeout=2).stdout.strip()
                attrs["git_sha"] = sha + ("+changes" if dirty else "")
        except (OSError, subprocess.SubprocessError):
            pass  # not a git checkout, or git isn't installed
        _environment = attrs
    return dict(_environment)


class Run:
    def __init__(self, solution, run_type="agent", title=None, folder=None, enabled=True, **attrs):
        self.id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        self._lock = threading.Lock()
        self._spans = 0
        self._ended = False
        self._outcome = None
        self._outcome_level = None
        self._tokens = []
        self._prompts = {}
        self._file = None
        if enabled:
            folder = Path(folder or os.environ.get("RUNBOARD_DIR") or Path.home() / ".runboard" / "runs")
            try:
                folder.mkdir(parents=True, exist_ok=True)
                self._file = open(folder / f"{self.id}.jsonl", "a", encoding="utf-8")
            except OSError:
                pass
        if self._file is None:
            return  # reporting is off or impossible: nothing to describe or to close later
        # What the caller passes wins over what was detected.
        merged = {**_environment_attrs(), **{k: v for k, v in attrs.items() if v is not None}}
        self.emit("run.start", run_type=run_type, solution=solution, title=title, attrs=merged)
        _open_runs.add(self)

    def emit(self, kind, **fields):
        """Writes one event. Fields set to None are left out. Safe to call
        from several threads."""
        event = {"v": VERSION, "ts": _now(), "run": self.id, "kind": kind}
        event.update({k: v for k, v in fields.items() if v is not None})
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                self._file.flush()
            except (OSError, ValueError):
                self._file = None

    def step(self, name, step_type="other", input=None, parent=None, announce=True, model=None):
        """Context manager that times a step and emits it when the block
        exits. Its parent is the step it was opened inside, unless given."""
        with self._lock:
            self._spans += 1
            span = f"s{self._spans}"
        if parent is None:
            outer = _current_step.get()
            if outer is not None and outer.run is self:
                parent = outer.span
        return Step(self, span, name, step_type, input, parent, announce, model)

    def _shared_prompt(self, text):
        """Writes a long system prompt once per run and returns its id, so a
        prompt repeated on every call doesn't fill the file."""
        with self._lock:
            known = self._prompts.get(text)
            if known is None:
                known = self._prompts[text] = f"p{len(self._prompts) + 1}"
                new = True
            else:
                new = False
        if new:
            self.emit("prompt", id=known, text=text)
        return known

    def log(self, level, message):
        self.emit("log", level=level, message=str(message))

    def metric(self, **metrics):
        self.emit("metric", metrics=metrics)

    def eval_case(self, case, passed, score=None, input=None, expected=None, output=None,
                  error=None, tags=None, failures=None, **metrics):
        """One test case of an eval run. For a failed case, `failures` is a
        list of short names of what was wrong (the field, the check), so
        Runboard can group failures: failures=["payment_terms", "subtotal"]."""
        named = [str(f)[:80] for f in (failures or []) if str(f).strip()][:30]
        self.emit("eval.case", case=case, passed=bool(passed), score=score, input=_text(input),
                  expected=_text(expected), output=_text(output), error=error, tags=tags,
                  failures=named or None, metrics=metrics or None)

    def set_outcome(self, outcome, level=None):
        """How the run came out, in the solution's own words ("QUARANTINED",
        "sent"), written when the run ends. level is "good", "warn" or "bad";
        warn and bad runs are flagged in Runboard even when the status is ok."""
        self._outcome = None if outcome is None else str(outcome)[:40]
        self._outcome_level = level if level in ("good", "warn", "bad") else None

    def end(self, status="ok", error=None):
        with self._lock:
            if self._ended:
                return
            self._ended = True
        self.emit("run.end", status=status, error=error, outcome=self._outcome,
                  outcome_level=self._outcome_level if self._outcome else None)
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
        _open_runs.discard(self)

    def __enter__(self):
        # Make this the run that runboard.step() and friends report to.
        self._tokens.append((_current_run.set(self), _current_step.set(None)))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._tokens:
            run_token, step_token = self._tokens.pop()
            _reset(_current_step, step_token)
            _reset(_current_run, run_token)
        if exc_type is None:
            self.end("ok")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.end("cancelled")
        else:
            self.end("error", f"{exc_type.__name__}: {exc}"[:1000])
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb):
        return self.__exit__(exc_type, exc, tb)


def _reset(var, token):
    try:
        var.reset(token)
    except ValueError:
        pass  # the block was left from a different context than it was entered in


def _count(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0


def _token_counts(usage):
    """Token counts from an OpenAI-style or Anthropic usage block, as
    keyword arguments for `Step.set_usage`. `input_tokens` comes out as the
    tokens charged at the normal rate; cached ones are counted beside it."""
    first = lambda *keys: next((v for v in (_get(usage, k) for k in keys) if v is not None), None)
    counts = {"input_tokens": first("prompt_tokens", "input_tokens"),
              "output_tokens": first("completion_tokens", "output_tokens")}
    read, written = _get(usage, "cache_read_input_tokens"), _get(usage, "cache_creation_input_tokens")
    details = first("prompt_tokens_details", "input_tokens_details")
    if read is not None or written is not None:
        # Anthropic: the three input counts are separate already.
        one_hour = _count(_get(_get(usage, "cache_creation"), "ephemeral_1h_input_tokens"))
        cache = {"cache_read_tokens": _count(read), "cache_write_tokens": max(_count(written), one_hour),
                 "cache_write_1h_tokens": one_hour}
    elif details is not None:
        # OpenAI-style: cached tokens are counted inside the prompt total.
        cached = _count(_get(details, "cached_tokens"))
        if cached and isinstance(counts["input_tokens"], (int, float)):
            counts["input_tokens"] = max(counts["input_tokens"] - cached, 0)
        cache = {"cache_read_tokens": cached}
    else:
        cache = {}
    counts.update({name: value for name, value in cache.items() if value})
    return counts


class Step:
    def __init__(self, run, span, name, step_type, input, parent, announce, model=None):
        self.run, self.span, self.name, self.step_type = run, span, name, step_type
        self.input, self.parent, self.model = input, parent, model
        self.output = None
        self.metrics = None
        self._token = None
        self._first_token_at = None
        self._request = None
        if announce:
            run.emit("step.start", span=span, name=name, step_type=step_type, parent=parent, model=model)
        self._started = time.perf_counter()

    def first_token(self):
        """Call when the first piece of a streamed reply arrives. Records the
        time to first token, and lets the generation speed be worked out."""
        if self._first_token_at is None:
            self._first_token_at = time.perf_counter()

    def set_usage(self, input_tokens=None, output_tokens=None, cost_usd=None, **more):
        """Adds token counts (and any other numbers) to the step's metrics.

        `input_tokens` are the tokens charged at the normal input rate. With
        prompt caching, pass the rest separately so cost comes out right:
        `cache_read_tokens`, `cache_write_tokens` (all writes) and
        `cache_write_1h_tokens` (the part of the writes with a one-hour
        lifetime). `usage_from` does this for you."""
        values = dict(input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost_usd, **more)
        self.metrics = {**(self.metrics or {}), **{k: v for k, v in values.items() if v is not None}}

    def usage_from(self, response):
        """Reads token counts from a model response: Ollama's native API,
        an OpenAI-style API, or Anthropic's. Takes a dict or an SDK object.
        Unknown shapes are ignored.

        Prompt-cache counts are read too, and `input_tokens` always ends up
        as the tokens charged at the normal rate, whichever way the provider
        counts:

          Anthropic     input_tokens already leaves cached tokens out;
                        cache_read_input_tokens and cache_creation_input_tokens
                        are recorded beside it, with the one-hour part of the
                        writes when the response breaks it down.
          OpenAI-style  prompt_tokens (or input_tokens) includes the cached
                        tokens reported under *_tokens_details.cached_tokens,
                        so they are taken off it. A cache-write count, where
                        one is reported, is not read: pass it yourself with
                        set_usage if your model charges for writes."""
        usage = _get(response, "usage")
        if _get(response, "eval_count") is not None or _get(response, "prompt_eval_count") is not None:
            # Ollama /api/chat and /api/generate. Durations are nanoseconds.
            output, nanos = _get(response, "eval_count"), _get(response, "eval_duration")
            speed = round(output / (nanos / 1e9), 1) if output and nanos else None
            self.set_usage(_get(response, "prompt_eval_count"), output, tokens_per_sec=speed)
        elif usage is not None:
            speed = _get(_get(response, "timings"), "predicted_per_second")  # llama.cpp
            self.set_usage(**_token_counts(usage),
                           tokens_per_sec=round(speed, 1) if isinstance(speed, (int, float)) else None)
        if self.model is None and isinstance(_get(response, "model"), str):
            self.model = _get(response, "model")

    def record_request(self, messages, model=None, **params):
        """Records the whole request of a model call, so Runboard's Lab tab
        can run it again with changes. `messages` is the chat message list
        (dicts with role and content); `params` are settings such as
        temperature=0, max_tokens=4096. Images are left out. Like every
        field, this is written to disk as plain text: don't pass secrets."""
        recorded, budget, omitted = [], MAX_REQUEST_TEXT, 0
        for message in messages or []:
            role = str(_get(message, "role") or "user")
            content = _get(message, "content")
            if isinstance(content, list):  # OpenAI-style parts: keep the text
                images = sum(1 for part in content if _get(part, "type") != "text")
                omitted += images
                texts = [str(_get(part, "text") or "") for part in content if _get(part, "type") == "text"]
                content = "\n".join(([f"[{images} image(s) not recorded]"] if images else []) + texts)
            elif content is None:
                content = ""
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, default=str)
            if len(content) > budget:
                content, cut = content[:budget], True
            else:
                cut = False
            budget -= len(content)
            if role == "system" and len(content) >= SHARED_PROMPT_MIN and not cut:
                recorded.append({"role": role, "prompt": self.run._shared_prompt(content)})
            else:
                recorded.append({"role": role, "content": content})
            if cut:
                break
        self._request = {"messages": recorded}
        if model or self.model:
            self._request["model"] = model or self.model
        settings = {k: v for k, v in params.items() if v is not None}
        if settings:
            self._request["params"] = settings
        if omitted:
            self._request["images_omitted"] = omitted
        if len(recorded) < len(messages or []) or budget == 0:
            self._request["truncated"] = True
        if self.model is None and model:
            self.model = model

    def __enter__(self):
        self._token = _current_step.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        finished = time.perf_counter()
        if self._token is not None:
            _reset(_current_step, self._token)
            self._token = None
        metrics = dict(self.metrics or {})
        if self._first_token_at is not None:
            metrics.setdefault("ttft_ms", round((self._first_token_at - self._started) * 1000, 1))
            generating = finished - self._first_token_at
            if metrics.get("output_tokens") and generating > 0:
                metrics.setdefault("tokens_per_sec", round(metrics["output_tokens"] / generating, 1))
        self.run.emit(
            "step",
            span=self.span,
            parent=self.parent,
            name=self.name,
            step_type=self.step_type,
            model=self.model,
            duration_ms=round((finished - self._started) * 1000, 1),
            status="ok" if exc_type is None else "error",
            error=None if exc_type is None else f"{exc_type.__name__}: {exc}"[:1000],
            input=_text(self.input),
            output=_text(self.output),
            request=self._request,
            metrics=metrics or None,
        )
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb):
        return self.__exit__(exc_type, exc, tb)


class _NoStep:
    """What runboard.step() hands back when no run is open: accepts
    everything a Step does and reports nothing."""

    span = parent = model = input = output = metrics = None

    def first_token(self):
        pass

    def set_usage(self, *args, **kwargs):
        pass

    def usage_from(self, response):
        pass

    def record_request(self, messages, model=None, **params):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _StepMaker:
    """Returned by runboard.step(): use it as `with` block or as a decorator."""

    def __init__(self, name, step_type, input, model, capture):
        self.name, self.step_type, self.input, self.model, self.capture = name, step_type, input, model, capture
        self._open = None

    def _make(self, name=None, input=None):
        run = _current_run.get()
        if run is None:
            return _NoStep()
        return run.step(name or self.name or "step", self.step_type,
                        input=self.input if input is None else input, model=self.model)

    def __enter__(self):
        self._open = self._make()
        return self._open.__enter__()

    def __exit__(self, *exc):
        return self._open.__exit__(*exc)

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, *exc):
        return self.__exit__(*exc)

    def __call__(self, fn):
        name = self.name or fn.__name__

        def describe(args, kwargs):
            if not self.capture:
                return None
            shown = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
            return ", ".join(shown)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                with self._make(name, describe(args, kwargs)) as s:
                    result = await fn(*args, **kwargs)
                    if self.capture:
                        s.output = result if isinstance(result, (str, dict, list)) else repr(result)
                    return result
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                with self._make(name, describe(args, kwargs)) as s:
                    result = fn(*args, **kwargs)
                    if self.capture:
                        s.output = result if isinstance(result, (str, dict, list)) else repr(result)
                    return result
        return wrapper


def step(name=None, step_type="other", input=None, model=None, capture=False):
    """A step in whichever run is open. Three ways to use it:

        with runboard.step("search", "tool", input=query) as step: ...
        @runboard.step("plan", "llm")
        @runboard.step                      # named after the function

    As a decorator, capture=True also records the arguments and the return
    value. Leave it off for functions that are passed secrets."""
    if callable(name):
        return _StepMaker(None, step_type, input, model, capture)(name)
    return _StepMaker(name, step_type, input, model, capture)


def current_run():
    """The run opened by the enclosing `with Run(...)`, or None."""
    return _current_run.get()


def current_step():
    """The innermost open step, or None."""
    return _current_step.get()


def log(level, message):
    run = _current_run.get()
    if run is not None:
        run.log(level, message)


def metric(**metrics):
    run = _current_run.get()
    if run is not None:
        run.metric(**metrics)


def set_outcome(outcome, level=None):
    run = _current_run.get()
    if run is not None:
        run.set_outcome(outcome, level)


def feedback(run_id, rating, reason=None, note=None, folder=None):
    """Records a person's verdict on a finished run: "good", "bad", or
    "none" to withdraw one. Call it when your own user rates an answer:

        runboard.feedback(run_id, "bad", reason="wrong value")

    `run_id` is `Run.id` of the run that produced the answer, so keep it
    with the answer. Returns False if the run's file isn't there."""
    if rating not in ("good", "bad", "none"):
        raise ValueError('rating must be "good", "bad" or "none"')
    folder = Path(folder or os.environ.get("RUNBOARD_DIR") or Path.home() / ".runboard" / "runs")
    path = folder / f"{run_id}.jsonl"
    event = {"v": VERSION, "ts": _now(), "run": run_id, "kind": "feedback", "rating": rating}
    if reason and rating != "none":
        event["reason"] = " ".join(str(reason).split())[:80]
    if note and rating != "none":
        event["note"] = str(note)
    try:
        if not path.is_file():
            return False
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False


def bind(fn):
    """Wraps `fn` so it reports to the run and step that are open now, even
    when it is called on another thread. Threads don't inherit them otherwise:

        pool.submit(runboard.bind(work), item)"""
    context = contextvars.copy_context()

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return context.copy().run(fn, *args, **kwargs)
    return wrapper


@atexit.register
def _end_open_runs():
    # A run left open would show as "running" forever.
    for run in list(_open_runs):
        run.end("error", "the program exited before this run was ended")
