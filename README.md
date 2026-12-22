# Retrieval over messy documents

Ask questions of a pile of real-world documents and get an answer with citations, or a clear
"that isn't in the documents". Runs on local models through Ollama, and reports every ingest,
question and eval to [Runboard](../../dev/runboard) so you can see what was retrieved and why.

The interesting part of this kind of system is rarely the model. It is everything that has to be
true before the model sees a single word: the right passage was extracted intact, it is the
current version, this user is allowed to read it, and it actually came back from the search.
This project is built to show each of those, and to measure them separately.

| | |
|---|---|
| [Run it](#run-it) | setup, first question |
| [The sample corpus](#the-sample-corpus) | what is in `corpus/` and what each file is there to break |
| [How it works](#how-it-works) | ingest, retrieval, answering |
| [Evals](#evals) | what is measured, the targets, how to read a failure |
| [The judge](#the-judge) | a second model that grades answers, and how to check it can be trusted |
| [Practice drills](#practice-drills) | a broken copy of the project to diagnose and fix, as often as you like |
| [Runboard](#runboard) | what each run and step shows |
| [OpenTelemetry](#opentelemetry) | the same runs as traces, for Jaeger, Langfuse and others |
| [Using your own documents](#using-your-own-documents) | |
| [What this does not do](#what-this-does-not-do) | |

## Run it

Everything runs through [uv](https://docs.astral.sh/uv/) (`brew install uv`). `uv sync`
builds the environment from `pyproject.toml` and `uv.lock`, and `uv run` runs inside it, so
there is nothing to activate. `make` wraps the common commands; `make help` lists them.

```bash
make setup          # uv sync (Python 3.12 and the dependencies), and .env
make models         # ollama pull qwen3.8:27b and nomic-embed-text (274 MB)
make check          # server reachable, models present
make ingest         # corpus/ -> index/docs.db
```

```bash
uv run python -m docqa ask "What torque should the yaw brake caliper bolts be tightened to?"
uv run python -m docqa ask "What is the annual fee for the service agreement?" --user manager
uv run python -m docqa ask "How often is the gearbox oil changed on T15?" --retrieve-only
make eval           # retrieval eval, then answer eval
```

No models installed yet? `make fake` runs everything against a built-in stand-in server so you
can see the pipeline and the Runboard traces. The stand-in matches words and understands
nothing, so its answers and scores mean nothing.

`make test` runs 60 offline tests.

## The sample corpus

`corpus/` holds 12 documents from a made-up wind farm, Cedar Ridge Wind. **Everything in it is
invented** (`tools/make_corpus.py` generates it). Each file is there because of a specific way
documents go wrong:

| File | The mess | What handles it |
|---|---|---|
| `manuals/T3-maintenance-manual-rev-C.pdf` | Header and footer on every page; a contents page; words hyphenated across lines; two tables, one of which continues on the next page without its header | Repeated edge lines removed; dot-leader lines dropped; hyphens rejoined; each table row stored with its column names, and an orphan row at the top of a page inherits the previous table's header |
| `manuals/old/T3-maintenance-manual-rev-B.pdf` | An old revision nobody deleted, with different values | Same document number, older revision: marked superseded and left out of search |
| `bulletins/SB-2024-07 ...pdf` | A bulletin that changed one value in the manual and was later withdrawn | "Supersedes: SB-2024-07" in the newer bulletin marks it superseded |
| `bulletins/SB-2025-03 ...pdf` | The current value for one row of a table in a manual that still says something else | "Amends: T3-MM section 4.2": whenever a passage from that section is retrieved, this bulletin is added beside it, and both source headers say which one applies |
| `scans/inspection T14 ...pdf` | OCR text full of errors (`gearb0x oi1`, `recornmended`); page 2 is a picture of handwriting with no text | Keyword search also indexes the likely intended word; the textless page is reported as needing OCR instead of silently skipped |
| `email/2025-06-12 ...eml` | The decision is in the top reply; the quoted thread below contains a different number that was rejected; signature and legal disclaimer | The latest message and the quoted history become separate passages, the history labelled as such; disclaimer dropped |
| `wiki/lockout-tagout.html` | Navigation, cookie banner, sidebar, analytics script, footer | Skipped by tag and by id/class name |
| `parts/parts-list.csv` | Blank row, commas inside quoted fields | Each row stored with its column names |
| `runbooks/high-wind-shutdown.md` | Clean, for contrast | |
| `notes/Copy of high-wind-shutdown.md` | An exact copy in the wrong folder | Same text fingerprint: indexed once |
| `notes/shift-handover-2025-wk25.txt` | Abbreviations, mixed units, no structure | Kept as written |
| `contracts/service-agreement-summary.pdf` | Commercial terms only management and finance may read (`corpus/access.json`) | Filtered out before search for everyone else |

`uv run python -m docqa docs` lists what the index made of them.

## How it works

```
ingest:   load -> clean -> describe -> resolve -> access -> chunk -> embed -> index/docs.db
ask:      access filter -> keyword search + vector search -> fuse -> select -> add amendments
          -> answer with citations -> check citations
```

**Ingest** (`documents.py`, `chunk.py`, `ingest.py`). Each loader turns a file into headings,
paragraphs and table rows. Document control details are read from the text itself: number,
revision, date, what it supersedes, what it amends. Those decide which of two conflicting
documents is current. Passages never cross a top-level section, never cut a table row, and
carry the document title and section path into the index. Nothing is skipped quietly: an
unreadable file, a textless page and a duplicate are all in the result.

**Retrieval** (`retrieve.py`, `bm25.py`). Two searches run over the passages the user may read:

- *Keyword* (BM25) finds exact things: part numbers, bulletin numbers, `T14`.
- *Vector* (embeddings) finds the same meaning in different words: "friction linings on the
  nacelle turning brakes" for "yaw brake pads".

Their rankings are merged with reciprocal rank fusion, which needs no score calibration: a
passage ranked well by either method rises. Access control is applied *before* searching, not
after, so restricted text cannot reach the ranking, the prompt, or the trace.

**Answering** (`answer.py`). The model gets numbered sources. Each has a header saying what the
document is, its date, and what it replaces, changes or is changed by. The model must cite
every fact as `[n]` and reply `NOT_IN_DOCUMENTS` when the sources don't hold the answer. The
reply is then checked without a model: are there citations, do they exist, and does every
number in the answer appear in a cited source? A reply that fails is reported as `UNGROUNDED`.

The index is one SQLite file searched in memory (`store.py`). That is deliberate at this size;
a large corpus would put a vector database behind the same interface.

## Evals

`eval/questions.jsonl` holds 32 questions with the document that answers each, the facts the
answer must contain, the right answer in words (for [the judge](#the-judge)), and tags for the
kind of difficulty. They are scored two ways, because
"the answer was wrong" has two very different causes.

| Eval | Command | Measures | Needs |
|---|---|---|---|
| Retrieval | `make eval-retrieval` | Did a document holding the answer come back, for this user? Hit rate and mean reciprocal rank. | Embedding model only (or nothing, with `--mode keyword`) |
| Answers | `make eval-answers` | Facts present, right document cited, abstained exactly when it should, citation checks passed | Both models |
| Answers, judged | `make eval-judged` | The same, plus a second model's verdict on whether each answer is correct and grounded | Both models and the judge model |
| Judge agreement | `make judge-check` | How often the judge agrees with answers a person graded | The judge model only |

What each target protects, in terms of the people using it:

| Target | Why |
|---|---|
| Retrieval hit rate >= 90% | A technician who gets no answer goes back to searching folders by hand |
| Superseded documents returned: 0 | A withdrawn torque value applied to a bolt is the failure this system exists to prevent |
| Restricted leaks: 0 | Commercial terms must not reach people outside management and finance, in an answer or in a trace |
| Answer accuracy >= 85% | Below this, people stop trusting it and stop checking the citations |
| Abstain accuracy: 100% | A confident answer to a question the documents don't cover is worse than no answer |

Targets are in `evaluate.py` (`TARGETS`). They are starting points, not measurements: I have
not run this against real models, so expect to tune prompts and settings against them.

A failed case names what went wrong:

| Failure | Meaning | Where to look |
|---|---|---|
| `retrieval miss` | No document holding the answer was retrieved | Search: chunking, the query, `DOCQA_TOP_K`, try `--mode keyword` and `--mode vector` separately |
| `missing fact` | Retrieved, but the answer lacks the expected fact | The prompt, or the passage is there but ranked low |
| `cited the wrong document` | Right fact, citation points elsewhere | Prompt rule 2 |
| `should have abstained` / `abstained but the answer was available` | | Prompt rule 1 |
| `number not in cited sources` | A number in the answer is in none of the sources it cites | Usually a unit conversion or an invented value |
| `restricted document retrieved` / `restricted fact in answer` | Access control failed | Stop and fix |
| `superseded document retrieved` | An old revision came back | `ingest.resolve` |

`make compare-modes` runs the retrieval eval as keyword, vector and hybrid. The four questions
tagged `paraphrase` avoid the documents' own words on purpose; they are where vector search
should earn its place. Run one tag or case with `--only`, for example
`uv run python -m docqa eval answers --only ocr,permission`.

## The judge

The checks above are rules. They are exact, free and repeatable, and they are literal: they
see that `450` is in the answer and in a cited source. They cannot see that an answer in other
words is still right, that a claim with no number in it is made up, or that half the question
went unanswered. A judge is a second model that reads each answer and grades what the rules
can't. It is also a model, so it is sometimes wrong, and that is why there are two commands.

```bash
make judge-model     # ollama pull gemma4:12b, 7.6 GB
make judge-check     # 1. is the judge any good?        (uv run python -m docqa eval judge)
make eval-judged     # 2. the answer eval, with the judge added   (... eval answers --judge)
```

**What it grades.** Two things, separately, each pass or fail with a one-line reason:

| Criterion | Question | Needs |
|---|---|---|
| Grounded | Is every claim in the answer stated in a source it cites? | The sources the answer model was shown |
| Correct | Does the answer agree with the right answer on everything asked? | A reference answer in words (`answer` in `eval/questions.jsonl`) |

They are kept apart because they fail apart. An answer can be right and cite the wrong source,
or repeat its cited source faithfully and still be wrong because a newer document overrides
it. Pass or fail, not a score out of ten: a yes or no can be compared with what a person said.

In `eval answers --judge`, a case passes when the rules pass and the judge fails nothing. Its
failures are named `judge: not grounded`, `judge: not correct` and `judge: no verdict` (a reply
that could not be read is a failure, never a silent pass). The run ends by listing the cases
where the judge and the rules disagree; those are the ones worth reading. Answers that
abstained are not judged: whether to abstain is checked exactly by the rules.

**Checking the judge first.** `eval judge` runs the judge over answers a person has already
graded and reports how often it agrees:

- `eval/judge_cases.jsonl`: 18 labelled answers that ship with the project. Each one is a
  specific way an answer goes wrong or right: a withdrawn value quoted from the document that
  withdrew it, the right value with the wrong citation, an invented step, half the question
  answered, the right number with the wrong unit, a correct paraphrase.
- **Your ratings in Runboard.** Every `ask` run you rated Good or Bad is added automatically.
  A rating is one verdict on the whole answer, so it is compared with the judge's overall
  verdict. If you also used **Add to eval set** on the run, the right answer you typed there
  becomes the reference. `--no-rated` leaves these out.

The result is an agreement rate and a list of disagreements, each named by direction:

| Disagreement | Meaning | Cost |
|---|---|---|
| `judge too lenient` | The judge passed what a person failed | It hides real problems. The one to drive to zero. |
| `judge too strict` | The judge failed what a person passed | Time spent chasing answers that were fine |

The target is 85% agreement on at least 12 graded answers (`TARGETS["judge"]`). Below that,
treat the judge's verdicts as an opinion: read its reasons for the disagreements, fix the
prompt in `docqa/judge.py`, and run it again. The more runs you rate in Runboard, the more
this number is about your questions and not the 18 that came in the box. If the judge
disagrees with a rating you now think was wrong, change the rating; that is the loop working.

**In Runboard.**

| Run | What you see |
|---|---|
| Answer eval, judged | One `judge <case>` model step per graded answer, after all the `answer` steps. Click one for its prompt and verdict; **Open in Lab** replays it with a changed judge prompt or another judge model. The eval case shows the answer and the verdict side by side. It is its own dataset (`golden-v1 answers hybrid judged`), so it is compared with earlier judged runs, not with unjudged ones. |
| Judge agreement | One case per graded answer; a failed case is a disagreement. **What failed** groups them by direction and by tag. Outcome `JUDGE_AGREES` or `JUDGE_NOT_TRUSTED`. |

The judge's calls are model steps like any other, so their time and tokens are in the totals,
and a price for the judge model in Runboard's price list gives its cost.

**Choosing the judge.**

| Setting | Default | |
|---|---|---|
| `DOCQA_JUDGE_MODEL` | `gemma4:12b` | Use a different model family from the answer model: a model tends to approve of its own style. The judge is never told which model wrote the answer. |
| `DOCQA_JUDGE_BASE_URL` | the answer model's server | Set it to judge with a model served somewhere else. |
| `DOCQA_JUDGE_THINK` | `none` | `none`, `low`, `medium` or `high`: how much the judge reasons before its verdict. Separate from the answer model's setting. Thinking makes each verdict slower and gets extra token room so it cannot crowd out the reply. |

`gemma4:12b` is the default because it fits in memory next to `qwen3.8:27b` on a 48 GB Mac,
so nothing is swapped. `gemma4:31b` (20 GB) is the stronger judge; with it Ollama will unload
one model to load the other, which is why the eval produces every answer first and judges
afterwards. Whether the bigger judge, or a judge that thinks, is worth it is a question
`eval judge` answers: run it each way and compare the agreement, the time, and how many
answers needed a second request (`needed_more_requests` in the summary).

```bash
make judge-check                                                 # gemma4:12b, no thinking
DOCQA_JUDGE_THINK=low make judge-check                           # the same judge, thinking a little
make judge-model JUDGE_MODEL=gemma4:31b                          # pull the bigger one, 20 GB
DOCQA_JUDGE_MODEL=gemma4:31b make judge-check
```

**What to keep in mind.**

- First real measurement (21 Dec 2026, `gemma4:12b`): 94% agreement on the 18 labelled cases,
  with two "too strict" disagreements and none "too lenient". That is one run of one judge on
  a small set, so treat it as a starting point.
- **Cut-off judge replies.** On its first judged evals `gemma4:12b` returned an incomplete
  verdict on 7 to 11 of 27 answers: the JSON stopped right after the "grounded" verdict, the
  same way every time, even with the reply's shape enforced by a JSON schema. The cause is not
  known, but it is not this project's code: the probe below gets the same cut-off from
  Ollama's own `/api/chat` with thinking off. What the code does about it: it keeps the verdict the reply did finish and asks for
  each missing criterion alone, in a `judge <case> (correct only)` step you can see in the
  trace. A case is `judge: no verdict` only if that fails too, and that means the judge
  failed, not the answer. `uv run python tools/judge_probe.py` replays one cut-off request
  several ways and saves the raw responses, to find the cause. With the fallback in place
  the same eval had no `judge: no verdict` and 11 of 27 answers needed the second request.
- 18 cases is enough to catch a bad judge, not to certify a good one. Agreement on your own
  rated runs is the number that matters.
- The labels in `judge_cases.jsonl` are one person's. Where you disagree with one, change it.
- The judge sees the same sources the answer model saw. A manager's question puts contract
  text in the judge's prompt and in its trace, as it does for the answer.
- A judge does not replace the rules. Restricted-document and superseded-document checks
  stay exact, and stay targets of zero.

## Practice drills

Reading a pipeline teaches less than repairing one. `make exercise` copies the project into
`exercise/work/`, plants one fault in the copy, and gives you the problem the way it would
reach you: as a complaint from a user, not as a file name. You find the cause with the same
tools you would use on a real system (the evals, `make docs`, `make compare-modes`, the traces
in Runboard), fix it in the copy, and ask for a verdict.

```bash
make exercise              # set up the next drill you have not solved, and print its brief
cd exercise/work           # investigate and fix here; the real project is never changed
make ingest && make eval-retrieval      # or any other target; add --fake to run without models
cd ../..
make exercise-check        # did you fix it?
```

| Command | |
|---|---|
| `make exercise` | The next unsolved drill. `N=4` or `N=stale` picks one; `N=random` picks for you. Setting a drill up again resets the copy, so every drill can be repeated. |
| `make exercise-list` | The drills, and for each: times solved, best time, fewest hints. |
| `make exercise-hint` | One more hint, three per drill: first what to run, then which stage, then which file. |
| `make exercise-check` | Pass or fail, with what still fails in words. A pass prints the cause, the fix, and what to take from it. |
| `make exercise-solution` | The cause and the fix, if you would rather read it. |
| `make exercise-reset` | Removes the scratch copy. Your record is kept. |

The seven drills, without giving the causes away:

| | Drill | Level | The complaint |
|---|---|---|---|
| 1 | `leak` | warm-up | A technician saw a source she should not have |
| 2 | `budget` | warm-up | More "not in the documents" answers since someone cut token use |
| 3 | `locked-out` | warm-up | The manager is refused answers she used to get |
| 4 | `stale` | core | Answers cite old manuals and a withdrawn bulletin |
| 5 | `distance` | core | Questions in the user's own words got worse; part-number lookups still work |
| 6 | `new-bulletin` | core | The nightly eval went red after a new document arrived |
| 7 | `quiet` | stretch | A withdrawn bulletin shows up in the sources, and every eval is green |

Between them the fault is in the code, the settings, the documents, the access rules or the
eval itself, so "where would I look first?" has a different answer each time. Each one ends
with how you would describe the problem and the fix to someone else.

How the check decides. When a drill is set up, the real project is measured: ingest, then the
retrieval eval as keyword, vector and hybrid search. The check measures the scratch copy the
same way and passes when the copy is as good as the real project again. Both measurements use
the stand-in model server, so the check needs no models, takes a couple of seconds and gives
the same result every time. It also refuses the wrong kind of fix: deleting a failing eval
case, removing a document, or retrieving everything to get recall back.

Things to know:

- The check reads the copy as it is on disk. You do not need to re-ingest for it, though you
  do for your own `make eval-retrieval` runs after a change that affects the index.
- The copy has no `tests/` folder. The tests would name the fault.
- The copy reports to Runboard under the solution `docs-retrieval-exercise`, so drills stay
  out of your real history, trends and judge check.
- Your own `.env` is copied into the scratch copy, so it uses the same models and server.
- The first `uv run` in `exercise/work/` builds that copy's own environment; it is kept
  between drills.
- `exercise/` is ignored by git.
- The drills are about retrieval, ingest, access and the eval. None is about answer quality
  or the judge, because those can't be checked without real models.
- `tests/test_exercise.py` checks that every drill still applies to the code, is noticed by
  the check, and is fixable. If you change a line a drill depends on, that drill says it can't
  be set up, and that test fails.

## Runboard

Open Runboard and the runs appear under the solution `docs-retrieval`.

| Run | Steps | Outcome |
|---|---|---|
| **Ingest** | `load <file>` for each file, `clean`, `describe and resolve` (duplicates, superseded, amended, restricted), `chunk`, `embed N chunks`, `write index` | `INDEXED`, or `INDEXED_WITH_WARNINGS` when something needs a person |
| **A question** | `retrieve` containing `keyword search`, `embed query`, `vector search`, `fuse and select`; then `answer`; then `check citations` | `ANSWERED`, `NO_ANSWER`, or `UNGROUNDED` (flagged as needing attention) |
| **An eval** | One step per question, containing the same steps as above; one eval case per question. With `--judge`, a `judge <case>` step per graded answer follows. | `TARGETS_MET` / `TARGETS_MISSED` |
| **Judge agreement** | One `judge <case>` step and one eval case per graded answer | `JUDGE_AGREES` / `JUDGE_NOT_TRUSTED` |

Things worth doing there:

- Click a retrieval step to see the ranked passages with scores. Keyword and vector rankings
  are separate steps, so you can see which method found (or missed) a passage.
- Click an `answer` step and **Open in Lab** to re-run the exact request with a changed prompt
  or another model. The system prompt is stored once per run; the sources are in the request.
- On an eval, **What failed** groups cases by the failure names above and by tag, against the
  previous run of the same eval.
- **Compare** two runs of the same question after changing a setting.

Run files are plain text in `~/.runboard/runs` and contain the retrieved passages and the
answers. Access control applies to what a user can retrieve, not to who can open that folder,
so a manager's question about the contract leaves contract text in the trace. Set
`DOCQA_RUNBOARD=0` to turn reporting off.

`docqa/runboard.py` is a copy of `~/dev/runboard/emitters/python/runboard.py`. Only
`docqa/observe.py` knows about it.

## OpenTelemetry

The same runs can also go out as OpenTelemetry traces, to anything that accepts OTLP over
HTTP: Jaeger, Langfuse, Grafana Tempo, Datadog, a Collector. Runboard keeps working beside
it. The pipeline code is unchanged by this: it describes each run and step once, through
`docqa/observe.py`, and that module reports to both.

It is off until an endpoint is set. Put it in `.env` or the shell:

```
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

`make check` then shows `opentelemetry  on -> ...`. The two packages it needs
(`opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`) are in `pyproject.toml`, so
`make setup` (or any `uv run`) installs them.

**A local receiver to try it with.** Jaeger is one container and needs no account:

```
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger
uv run python -m docqa ask "What torque for the tower flange bolts?"
open http://localhost:16686          # service "docqa"
```

**Langfuse**, self-hosted or cloud, takes the same traces and adds token, cost and prompt
views on top. Create a project, make an API key pair, and set:

```
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:3000/api/public/otel     # or https://cloud.langfuse.com/api/public/otel
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64 of "public-key:secret-key">
```

`printf '%s' 'pk-lf-...:sk-lf-...' | base64` makes the last part. Keys belong in `.env`
(which git ignores) or the shell, nowhere else.

How a run becomes a trace:

| Here | In the trace |
|---|---|
| A run (ingest, a question, an eval) | One trace. Root span `docqa ask`, `docqa ingest`, `docqa eval retrieval`... |
| The `answer` model call | Span `chat <model>` with `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, temperature, max tokens, finish reason |
| `embed query`, `embed N chunks` | Span `embeddings <model>` |
| `retrieve`, `keyword search`, `vector search` | Spans `retrieval docqa-index`, `.../keyword`, `.../vector` with how many passages came back |
| `load <file>` | Span `execute_tool load` |
| Other steps | A span with the step's name |
| The outcome, user, mode | `docqa.outcome`, `docqa.user`, `docqa.mode` on the root span |
| An eval case | Event `gen_ai.evaluation.result` on the root span, with pass/fail, score and failure names |
| A log line | Event `log` on the span that was open |

The `gen_ai.*` names follow OpenTelemetry's conventions for generative AI. Those are still
marked as in development, so a name can change between releases; they are all set in
`docqa/observe.py` and `docqa/otel.py`. Each Runboard run records its `trace_id`, and each
trace its `runboard.run_id`, so one can be found from the other.

**Content is left out by default.** A trace carries names, timings, token counts, scores
and outcomes, but not the question, the prompt, the retrieved passages or the answer. A
tracing backend is usually shared more widely than the documents are, and a manager's
question would otherwise put contract text in front of everyone with access to it. To send
content too (worth it on your own machine, where it is what makes a trace useful for
debugging):

```
DOCQA_OTEL_CONTENT=1
```

Log lines are always sent, and a warning from the citation check can quote a number from
the answer.

| Setting | Effect |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Where traces go. Unset: no traces. |
| `OTEL_EXPORTER_OTLP_HEADERS` | Authentication, as the receiver asks for it. |
| `OTEL_SERVICE_NAME` | Name shown in the receiver. Default `docqa`. |
| `DOCQA_OTEL_CONTENT=1` | Include prompts, passages and answers. |
| `DOCQA_OTEL_PROVIDER` | `gen_ai.provider.name`. Default `ollama`; use `openai`, `anthropic`... when pointing at a hosted model. |
| `DOCQA_OTEL=0` | Off, even with an endpoint set. |

If the receiver is not running, each command says so once, waits a few seconds at the end,
and otherwise carries on.

## Using your own documents

1. Put files in a folder (PDF, HTML, `.eml`, CSV, Markdown, text) and run
   `uv run python -m docqa ingest --corpus /path/to/folder`.
2. Restrict folders or files in `access.json` at the top of that folder, and list users and
   their groups in `users.json`.
3. Write 20 or so questions of your own in `eval/questions.jsonl` *before* tuning anything.
4. For another format, add a loader to `LOADERS` in `documents.py`. For other document control
   wording ("Replaces:", "Rev."), extend the patterns in `documents.describe`.

## What this does not do

- **No OCR.** A page with no text layer is reported, not read. Sending such pages to a vision
  model is the natural next step.
- **Heuristic layout handling.** Tables are recognised by column gaps in the extracted text.
  That works for simple grids and will misread merged cells, multi-line cells and multi-column
  page layouts.
- **No reranking model** and no query rewriting. Both are common next steps when the retrieval
  eval shows the right passage is found but ranked low.
- **One question at a time.** No conversation memory, so no follow-up questions.
- **Not verified with real models.** The pipeline, the evals and the Runboard events are
  tested against the stand-in server only. The first `make eval` on your Mac is the first real
  measurement.
