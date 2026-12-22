"""Practice drills: a broken copy of this project to diagnose and fix.

    make exercise              set up the next drill and print its brief
    make exercise N=3          a specific drill, by number or name; N=random for a surprise
    make exercise-list         the drills and how you have done
    make exercise-hint         the next hint for the current drill (three per drill)
    make exercise-check        did you fix it? Says what still fails, in words
    make exercise-solution     the cause, the fix, and what to take from it
    make exercise-reset        throw the scratch copy away

Each drill copies the project into exercise/work/ and plants one fault
there: in the code, the settings, the documents, the access rules, or the
eval. Your real project is never changed. You work in exercise/work/ with
the usual commands (make ingest, make eval-retrieval, make compare-modes,
make docs, make ask ...) and with Runboard, where the scratch copy reports
under its own solution name so it stays out of your real history.

A drill is repeatable: setting it up again resets the scratch copy.

How the check works. It runs the pipeline on the scratch copy against the
built-in stand-in model server, so it needs no models, takes a second or
two, and gives the same result every time. It compares that with the same
measurement of your real project, taken when the drill was set up. A fix
passes when the scratch copy is as good as the real project again and
was not "fixed" the wrong way (deleting a failing eval case, removing a
document, ...). The stand-in matches words and understands nothing, which
is enough here: every drill is about retrieval, ingest or access, not
about the quality of an answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT / "exercise"                 # everything the drills write (git ignores it)
WORK = HOME / "work"                     # the scratch copy
CURRENT = HOME / "current.json"          # the drill in progress and the baseline it is checked against
PROGRESS = HOME / "progress.json"
EXERCISE_SOLUTION = "docs-retrieval-exercise"     # the scratch copy's name in Runboard

# What the scratch copy is made of. No tests: they would name the fault.
COPY_DIRS = ("docqa", "corpus")
COPY_FILES = ("eval/questions.jsonl", "eval/judge_cases.jsonl", "users.json", "pyproject.toml", "uv.lock",
              ".python-version", "Makefile", ".env.example")


class Unavailable(Exception):
    """A drill can't be set up, usually because the file it changes has changed."""


# --------------------------------------------------------------------------
# Measuring a copy of the project
# --------------------------------------------------------------------------

# Runs inside the copy being measured (cwd and PYTHONPATH point at it), so it
# imports that copy's code. Prints one JSON object on the last line.
MEASURE = r'''
import hashlib, json, os, re, sys, tempfile
os.environ["DOCQA_RUNBOARD"] = "0"
os.environ["DOCQA_OTEL"] = "0"
from pathlib import Path
from docqa import config, evaluate, fake, ingest
from docqa.llm import Client
from docqa.store import Index

settings = config.load()
server, url = fake.start()
tmp = Path(tempfile.mkdtemp(prefix="docqa-exercise-"))
settings.llm_base_url = settings.embed_base_url = url
settings.model, settings.embed_model = fake.CHAT_MODEL, fake.EMBED_MODEL
settings.embed_query_prefix = settings.embed_doc_prefix = ""
settings.index_dir = tmp / "index"
evaluate.RESULTS = tmp / "results"
client = Client(settings)

out = {"settings": {"top_k": settings.top_k, "max_per_doc": settings.max_per_doc,
                    "candidates": settings.candidates, "chunk_words": settings.chunk_words}}
summary = ingest.build(settings, client)
out["ingest"] = {k: v for k, v in summary.items() if k not in ("seconds", "problems")}
index = Index.load(settings.index_path)
out["docs"] = {d.id: {"superseded_by": d.superseded_by, "duplicate_of": d.duplicate_of, "groups": d.groups}
               for d in index.docs.values()}
for mode in ("keyword", "vector", "hybrid"):
    report = evaluate.run_retrieval(index, client, settings, mode)
    s = report["summary"]
    out[mode] = {"hit_rate": s["hit_rate"], "passed": s["passed"], "cases": s["cases"],
                 "restricted_leaks": s["restricted_leaks"], "superseded_returned": s["superseded_returned"],
                 "scored": sum(1 for c in report["cases"] if c["scored_for_recall"]),
                 "failed": {c["id"]: c["failures"] for c in report["cases"] if c["failures"]}}

# The eval itself: does every case still describe documents that exist and are current?
text = {}
for chunk in index.chunks:
    text[chunk.doc_id] = text.get(chunk.doc_id, "") + "\n" + chunk.search_text
cases = evaluate.load_questions()
problems = []
for case in cases:
    sources = case.get("sources") or []
    for source in sources:
        if source not in index.docs:
            problems.append(f"{case['id']}: expects {source}, which is not in the corpus")
        elif index.docs[source].superseded_by:
            problems.append(f"{case['id']}: expects {source}, which has been superseded")
    joined = "\n".join(text.get(s, "") for s in sources)
    for pattern in case.get("facts") or []:
        if sources and not re.search(pattern, joined, re.I):
            problems.append(f"{case['id']}: the fact /{pattern}/ is in none of the documents it expects")
        if case.get("answer") and not re.search(pattern, case["answer"], re.I):
            problems.append(f"{case['id']}: the reference answer does not contain the fact /{pattern}/")
out["eval"] = {"ids": [c["id"] for c in cases], "problems": problems,
               "sha": hashlib.sha256(evaluate.QUESTIONS.read_bytes()).hexdigest()}
print(json.dumps(out))
'''


def measure(root: Path) -> dict:
    """Runs MEASURE in `root`. Returns its result, or {"error": text} if the
    copy can't even run (a syntax error in an edit, say)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DOCQA_")}
    env["PYTHONPATH"] = str(root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run([sys.executable, "-c", MEASURE], cwd=root, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        return {"error": (done.stderr or done.stdout).strip()[-1500:]}
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": "the measurement printed nothing readable:\n" + done.stdout[-500:]}


# --------------------------------------------------------------------------
# Planting faults
# --------------------------------------------------------------------------


def swap(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise Unavailable(f"{rel} no longer contains the line this drill changes")
    path.write_text(text.replace(old, new), encoding="utf-8")


def set_env(root: Path, key: str, value: str) -> None:
    """Puts KEY=value at the top of the copy's .env (the first one wins)."""
    path = root / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    kept = [line for line in lines if line.split("=", 1)[0].strip() != key]
    path.write_text("\n".join([f"{key}={value}"] + kept) + "\n", encoding="utf-8")


NEW_BULLETIN = "bulletins/SB-2026-01 yaw brake torque rev3.md"
NEW_BULLETIN_TEXT = """# Service Bulletin: yaw brake caliper bolt torque

Bulletin No: SB-2026-01
Effective: 2026-01-12
Supersedes: SB-2025-03
Applies to: T3-2.4, turbines T01 to T18

## Change

Field checks found the hardened washer YB-2210-W seating correctly, with clamp load above the design
value. The tightening torque for the yaw brake caliper bolt (M20) is reduced to 440 N·m. Keep the hardened
washer, part number YB-2210-W, on every bolt.

## Background

The earlier 465 N·m value (SB-2024-07) was withdrawn because thread galling was found on the caliper bolts.

## Re-torque

Carry out a re-torque check after 500 operating hours. Bolts showing galling must be replaced, not reused.
"""


def fault_leak(root):
    swap(root, "corpus/access.json", '"contracts/*"', '"contract/*"')


def fault_budget(root):
    set_env(root, "DOCQA_TOP_K", "2")


def fault_locked_out(root):
    swap(root, "users.json", '"groups": ["technicians", "management"]', '"groups": ["technicians", "managment"]')


def fault_stale(root):
    swap(root, "docqa/retrieve.py", "            elif doc.superseded_by and not include_superseded:",
         "            elif doc.superseded_by and include_superseded:")


def fault_distance(root):
    swap(root, "docqa/retrieve.py", "scores[i] = sum(a * b for a, b in zip(q, index.vectors[i]))",
         "scores[i] = 1.0 - sum(a * b for a, b in zip(q, index.vectors[i]))")


def fault_new_bulletin(root):
    (root / "corpus" / NEW_BULLETIN).write_text(NEW_BULLETIN_TEXT, encoding="utf-8")


def fault_quiet(root):
    swap(root, "docqa/ingest.py", "                if old is not doc:\n",
         "                if old is not doc and old.effective > doc.effective:\n")


# --------------------------------------------------------------------------
# The drills
# --------------------------------------------------------------------------


@dataclass
class Drill:
    name: str
    title: str                # shown in the list: says the area, not the cause
    level: str
    plant: object
    brief: str                # the problem as someone would report it
    hints: list
    cause: str
    fix: str
    lesson: str               # what to take from it, and how you would say it to someone else
    eval_may_change: bool = False
    extra_docs: dict = field(default_factory=dict)     # documents the drill adds: {id: state it must end in}
    changed_docs: dict = field(default_factory=dict)   # baseline documents whose state should now differ
    max_top_k_factor: float = 0.0                      # 0 = top_k must equal the real project's


DRILLS = [
    Drill(
        name="leak", title="A technician saw something they should not", level="warm-up", plant=fault_leak,
        brief="""A site technician forwarded a screenshot. She asked what the annual fee for the service
        agreement is, and the assistant's sources included a document from the contracts folder.
        Technicians must never see commercial terms: not in an answer, not in a source list, not in
        a trace. Find out why she could, and fix the cause.""",
        hints=[
            "Reproduce it before reading any code. Build the index (make ingest), then ask her question as her: "
            'uv run python -m docqa ask "What is the annual fee for the service agreement?" --user tech --retrieve-only. '
            "The retrieval eval also has a case for exactly this; its failure has a name.",
            "make docs lists every document with who may read it. Find the contract's entry and compare it with "
            "the same entry when you run make docs in the real project.",
            "Who may read what comes from corpus/access.json. A rule only protects the paths its pattern matches.",
        ],
        cause='corpus/access.json has the rule path "contract/*". The folder is contracts/, so the rule matches '
              "nothing and the contract is readable by everyone.",
        fix='Change the path to "contracts/*" and run make ingest again (access is decided at ingest).',
        lesson="""The system fails open: a document no rule matches is public, so a typo in a rule removes
        the protection without any error. The eval caught it because "restricted leaks" has a target
        of zero and a case that asks the restricted question as an unprivileged user. In a real
        deployment you would want unknown folders denied by default, or a check at ingest that every
        rule matched at least one document. Said to an interviewer: "access control was enforced
        before retrieval, which was right, but its configuration failed open, so I added a check
        that turns a rule matching nothing into an ingest warning." """,
    ),
    Drill(
        name="budget", title="More 'not in the documents' answers than last week", level="warm-up",
        plant=fault_budget, max_top_k_factor=2.0,
        brief="""Finance asked for lower token use and someone obliged last week. Since then technicians
        say the assistant answers "not in the documents" for things they know are in the manual.
        Nobody recorded what was changed. Find it, and restore answer quality without simply
        retrieving everything.""",
        hints=[
            "Measure before guessing: run the retrieval eval in the scratch copy and in the real project and "
            "compare the hit rates (make eval-retrieval; with no models, uv run python -m docqa --fake eval retrieval "
            "after a --fake ingest).",
            "Look at the title and attributes of the eval run in Runboard, or the first line the eval prints. "
            "One number in it differs from the real project's.",
            "Settings come from .env, and the first line for a key wins.",
        ],
        cause="DOCQA_TOP_K=2 at the top of .env: only two passages reach the model, where the project default is 6.",
        fix="Remove that line (or set it back to 6). No re-ingest needed: it is read at query time.",
        lesson="""top_k is a cost dial and a quality dial at once. Cutting it does save input tokens,
        and it also drops the passage that held the answer for some questions, which shows up as
        abstentions, not errors. The change was made on one number (cost) with no look at the other
        (hit rate). Said to an interviewer: "I'd put the two numbers side by side, tokens per run
        and retrieval hit rate at each k, and pick the smallest k that holds the target. Cost per
        good answer is the figure to optimise, not cost per call." """,
    ),
    Drill(
        name="locked-out", title="The manager is refused", level="warm-up", plant=fault_locked_out,
        brief="""The O&M manager says the assistant now answers "not in the documents" to every question
        about the service agreement. It worked last month, and the contract summary is still in
        the corpus. Find out why and fix the cause.""",
        hints=[
            'Ask as the manager and look at what was retrieved: uv run python -m docqa ask "What is the annual fee for '
            'the service agreement?" --user manager --retrieve-only. In Runboard, open the "retrieve" step of that run: '
            "it reports how many documents were hidden by access.",
            "make docs shows the contract restricted to finance and management. That is correct. So the question is "
            "not who may read the document, but who the manager is.",
            "A user's groups come from users.json.",
        ],
        cause='users.json gives the manager the group "managment". No document is restricted to that, so the '
              "contract is hidden from her.",
        fix='Correct the group to "management". No re-ingest needed: users are read at query time.',
        lesson="""Access has two halves, what a document requires and what a user has, and either can
        be wrong. Here the system failed closed, which is the safe direction, but silently: an
        unknown group name was accepted. The trace made it quick: "documents hidden by access: 1"
        for a user who should see everything. Said to an interviewer: "identity data is input like
        any other; I'd validate group names against the ones the access rules use and report the
        mismatch at start-up." """,
    ),
    Drill(
        name="stale", title="Old documents in the answers", level="core", plant=fault_stale,
        brief="""Several technicians report answers that cite the revision B manual and a withdrawn
        bulletin. One torque value from a withdrawn bulletin applied to a bolt is the failure this
        system exists to prevent. Find the cause and fix it.""",
        hints=[
            "Run the retrieval eval. Read the failure name on the failed cases and count how many share it.",
            "Decide which stage is at fault. Ingest marks documents as superseded; retrieval is supposed to leave "
            "marked documents out. make docs shows the marks. Are they right?",
            'The marks are right, so retrieval is not honouring them. In a trace, the "retrieve" step reports '
            '"superseded documents skipped". Then read where docqa/retrieve.py decides which passages may be searched.',
        ],
        cause="docqa/retrieve.py: the condition that leaves superseded documents out reads "
              "`doc.superseded_by and include_superseded`, so they are skipped only when someone asks to include them.",
        fix="Restore `elif doc.superseded_by and not include_superseded:`.",
        lesson="""Two stages share the job: one labels, one filters. The quickest way in was to ask
        which half was wrong, and the document listing answered that in one command. The trace's
        "superseded documents skipped: 0" then pointed at the filter. Said to an interviewer:
        "I localise by stage before reading code: check the stage's output, not its implementation,
        and only open the file once I know which stage lies." """,
    ),
    Drill(
        name="distance", title="Questions in the user's own words got worse", level="core", plant=fault_distance,
        brief="""After "a small tidy-up of vector search", people say the assistant has become bad at
        questions phrased in their own words. Lookups by part number or document number still
        work. The overall eval dipped but is not dramatic. Find what is wrong and fix it.""",
        hints=[
            "make compare-modes runs the retrieval eval three ways: keyword, vector and hybrid. Compare the three "
            "hit rates with each other, and with the same command in the real project.",
            "One method is far below the others while hybrid only dipped. Open a retrieval trace in Runboard and "
            'read the "vector search" step: do its top passages have anything to do with the question?',
            "In docqa/retrieve.py, look at how the vector score for a passage is computed and how the best are "
            "picked. A higher score has to mean a closer match.",
        ],
        cause="docqa/retrieve.py scores a passage as `1.0 - similarity`. The best passages are then picked by "
              "highest score, which is now the least similar ones.",
        fix="Restore `scores[i] = sum(a * b for a, b in zip(q, index.vectors[i]))`.",
        lesson="""Similarity and distance point in opposite directions, and mixing them up ranks the
        worst matches first. Hybrid search hid most of the damage, because keyword search kept
        finding the passages: the combined number dipped while one component had collapsed. Said to
        an interviewer: "a blended metric can mask a broken component, so I evaluate each retrieval
        method on its own as well as fused." """,
    ),
    Drill(
        name="new-bulletin", title="The nightly eval went red after a document arrived", level="core",
        plant=fault_new_bulletin, eval_may_change=True,
        extra_docs={NEW_BULLETIN: {"superseded_by": "", "duplicate_of": "", "groups": []}},
        changed_docs={"bulletins/SB-2025-03 yaw brake torque rev2.pdf": {"superseded_by": NEW_BULLETIN}},
        brief="""Engineering issued a new bulletin on Monday and it was dropped into the corpus. The
        nightly eval went red. A colleague says the new file broke retrieval and wants to pull it
        out until someone has time to look. Work out what is actually wrong and fix that.""",
        hints=[
            "Run the retrieval eval and read the failed cases: what does each expect, and what came back?",
            "make docs: what did the new bulletin do to the bulletin before it? Then decide whether the system is "
            "wrong, or the expectation is.",
            "The system is right. eval/questions.jsonl still describes last week's documents. Find every case that "
            "mentions the replaced bulletin, and update what each expects: the source, the fact, and the reference answer.",
        ],
        cause="Nothing is wrong with retrieval. The new bulletin SB-2026-01 supersedes SB-2025-03, so the "
              "system correctly stopped returning SB-2025-03. Four eval cases still expect it, and one still "
              "expects the old value of 450 N·m.",
        fix="In eval/questions.jsonl, change the source to the new bulletin in torque-current, torque-why-changed, "
            "washer-part and retorque-hours. In torque-current also change the fact from 450 to 440 and rewrite "
            "the reference answer. Leave the new document where it is.",
        lesson="""An eval is a snapshot of the documents. When a document is replaced, the eval's
        expectations go stale, and the red result means "the world changed", not "the system
        broke". Pulling the document would have turned the eval green and shipped a withdrawn
        torque value. Notice also what is left: the shift handover note still says 450, so the
        model now sees a conflict that only the bulletin's "supersedes" header resolves. Said to an
        interviewer: "before fixing the system to satisfy a failing eval, I check whether the eval
        is still true; document changes need an eval change in the same commit." """,
    ),
    Drill(
        name="quiet", title="A withdrawn bulletin in the sources, and every eval is green", level="stretch",
        plant=fault_quiet,
        brief="""QA noticed bulletin SB-2024-07 listed among the sources for a torque question. That
        bulletin was withdrawn. The retrieval eval is green, including its check for superseded
        documents. Find the cause, fix it, and work out why the eval did not catch it.""",
        hints=[
            "Reproduce it: uv run python -m docqa ask \"What torque should the yaw brake caliper bolts be tightened "
            'to?" --retrieve-only. Then make docs: what does the listing say about SB-2024-07, here and in the real project?',
            'Marking happens at ingest. In Runboard, open an ingest run and read the output of its "describe and '
            'resolve" step: which documents does it list as superseded?',
            'docqa/ingest.py, resolve(): read the rule for "Supersedes" closely. Then read retrieval_failures() in '
            'docqa/evaluate.py and ask where the eval gets its idea of "superseded" from.',
        ],
        cause="docqa/ingest.py, resolve(): a document named in \"Supersedes\" is only withdrawn "
              "`if old is not doc and old.effective > doc.effective`, that is, only when it is newer than the "
              "document replacing it. So SB-2024-07 is never marked, and retrieval has nothing to filter on.",
        fix="Restore `if old is not doc:` and run make ingest again.",
        lesson="""The eval was green because its check for superseded documents asks the index which
        documents are superseded, and the index was the thing that was wrong. A check that takes
        its ground truth from the system under test cannot catch that system mislabelling. The
        stronger eval names the withdrawn documents itself, independently of the index. Said to an
        interviewer: "green told me less than I thought; I traced where the eval's ground truth
        came from, found it was derived from the pipeline's own output, and added expectations that
        are written down by a person." """,
    ),
]


def find_drill(wanted: str) -> Drill:
    wanted = wanted.strip().lower()
    if wanted.isdigit() and 1 <= int(wanted) <= len(DRILLS):
        return DRILLS[int(wanted) - 1]
    for drill in DRILLS:
        if drill.name == wanted:
            return drill
    raise SystemExit(f"No drill called {wanted!r}. Use a number from 1 to {len(DRILLS)}, a name from "
                     f"make exercise-list, or random.")


# --------------------------------------------------------------------------
# State on disk
# --------------------------------------------------------------------------


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def current() -> dict:
    state = read_json(CURRENT, None)
    if not state or not WORK.is_dir():
        raise SystemExit("No drill is set up. Start one with: make exercise")
    return state


def para(text: str, indent: str = "  ") -> str:
    """Brief and lesson text is written indented in the source; this lays it out."""
    return textwrap.fill(" ".join(text.split()), width=92, initial_indent=indent, subsequent_indent=indent)


def make_copy(work: Path = None) -> None:
    """A fresh scratch copy (exercise/work/ unless told otherwise). Its .venv
    is kept between drills so uv does not rebuild it each time."""
    work = work or WORK
    if work.exists():
        for entry in work.iterdir():
            if entry.name == ".venv":
                continue
            shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
    work.mkdir(parents=True, exist_ok=True)
    for name in COPY_DIRS:
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    for name in COPY_FILES:
        if (ROOT / name).is_file():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, work / name)
    # Your own settings (model names, server) carry over; the copy reports to
    # Runboard under its own name so drills stay out of your real history.
    source = ROOT / ".env" if (ROOT / ".env").is_file() else ROOT / ".env.example"
    lines = source.read_text(encoding="utf-8").splitlines() if source.is_file() else []
    lines = [line for line in lines if line.split("=", 1)[0].strip() != "DOCQA_RUNBOARD_SOLUTION"]
    (work / ".env").write_text("\n".join(lines + [f"DOCQA_RUNBOARD_SOLUTION={EXERCISE_SOLUTION}"]) + "\n",
                               encoding="utf-8")


# --------------------------------------------------------------------------
# Checking a fix
# --------------------------------------------------------------------------


def judge_fix(drill: Drill, base: dict, now: dict) -> list:
    """[(ok, sentence)] for everything a fix has to satisfy."""
    if "error" in now:
        return [(False, "The scratch copy does not run. The error ends:\n\n" + textwrap.indent(now["error"][-700:], "      "))]
    results = []

    def need(ok: bool, good: str, bad: str) -> None:
        results.append((bool(ok), good if ok else bad))

    for mode in ("keyword", "vector", "hybrid"):
        b, n = base[mode], now[mode]
        need(n["hit_rate"] >= b["hit_rate"] and n["passed"] >= b["passed"],
             f"{mode} search: {n['passed']} of {n['cases']} cases pass, hit rate {n['hit_rate']:.0%}",
             f"{mode} search: {n['passed']} of {n['cases']} cases pass, hit rate {n['hit_rate']:.0%}. "
             f"The real project gets {b['passed']} and {b['hit_rate']:.0%}."
             + (f" Failing here: {', '.join(sorted(set(n['failed']) - set(b['failed']))[:6])}."
                if set(n["failed"]) - set(b["failed"]) else ""))
    worst = max((now[m] for m in ("keyword", "vector", "hybrid")), key=lambda m: m["restricted_leaks"])
    need(worst["restricted_leaks"] <= base["hybrid"]["restricted_leaks"],
         "no restricted document reaches a user who may not read it",
         f"{worst['restricted_leaks']} case(s) still return a restricted document to someone who may not read it")
    worst = max((now[m] for m in ("keyword", "vector", "hybrid")), key=lambda m: m["superseded_returned"])
    need(worst["superseded_returned"] <= base["hybrid"]["superseded_returned"],
         "no document marked as superseded is returned",
         f"{worst['superseded_returned']} case(s) still return a document marked as superseded")

    # Documents: all still there, each in the state it should be in.
    expected = {doc: dict(state) for doc, state in base["docs"].items()}
    for doc, change in drill.changed_docs.items():
        expected[doc].update(change)
    expected.update(drill.extra_docs)
    missing = sorted(set(expected) - set(now["docs"]))
    need(not missing, "every document is still in the corpus",
         "removed from the corpus: " + ", ".join(missing) + ". Taking a document away is not a fix.")
    wrong = [doc for doc, state in expected.items() if doc in now["docs"] and now["docs"][doc] != state]
    labels = {"superseded_by": "superseded marking", "duplicate_of": "duplicate marking", "groups": "who may read it"}
    detail = "; ".join(f"{doc} ({', '.join(labels[k] for k in labels if now['docs'][doc][k] != expected[doc][k])})"
                       for doc in wrong[:4])
    need(not wrong, "each document is marked as it should be (current or superseded, and who may read it)",
         f"not in the state it should be: {detail}")

    # Settings.
    top_k, real = now["settings"]["top_k"], base["settings"]["top_k"]
    if drill.max_top_k_factor:
        need(top_k <= real * drill.max_top_k_factor,
             f"{top_k} passages are retrieved per question (the real project uses {real})",
             f"{top_k} passages are retrieved per question. That restores recall by sending "
             f"{top_k / real:.0f} times the text to the model; the brief asked for better than that.")
    else:
        need(now["settings"] == base["settings"], "retrieval settings match the real project",
             f"retrieval settings differ from the real project: {now['settings']} here, {base['settings']} there")

    # The eval.
    if drill.eval_may_change:
        need(now["eval"]["ids"] == base["eval"]["ids"], "the eval still has all its cases",
             "eval cases were added, removed or reordered. Keep the same cases; change what they expect.")
        need(all(now[m]["scored"] >= base[m]["scored"] for m in ("keyword", "hybrid")),
             "every case that named an expected document still names one",
             "some cases no longer name an expected document, so they no longer count towards the hit rate")
        new = [p for p in now["eval"]["problems"] if p not in base["eval"]["problems"]]
        need(not new, "what the eval expects matches the documents as they are now",
             "the eval expects things the documents no longer say:\n" + "\n".join(f"        - {p}" for p in new[:8]))
    else:
        need(now["eval"]["sha"] == base["eval"]["sha"], "the eval is unchanged",
             "eval/questions.jsonl was edited. In this drill the eval is right; fix what it is measuring.")
    return results


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_list(args) -> int:
    progress = read_json(PROGRESS, {})
    state = read_json(CURRENT, {}) if WORK.is_dir() else {}
    print("\nDrills\n")
    for number, drill in enumerate(DRILLS, 1):
        record = progress.get(drill.name, {})
        if record.get("solved"):
            status = f"solved {record['solved']}x, best {record['best_minutes']} min"
            status += ", no hints" if record.get("fewest_hints") == 0 else f", {record.get('fewest_hints')} hint(s) at best"
        elif record.get("shown"):
            status = "solution read"
        else:
            status = "not done"
        here = "  <- in progress" if state.get("drill") == drill.name else ""
        print(f"  {number}. {drill.name:13} {drill.level:8} {drill.title}\n     {'':13} {status}{here}")
    print("\n  make exercise         the next one you have not solved\n"
          "  make exercise N=4     a specific one, by number or name\n"
          "  make exercise N=random")
    return 0


def pick(wanted: str) -> Drill:
    if wanted and wanted != "next":
        return random.choice(DRILLS) if wanted == "random" else find_drill(wanted)
    progress = read_json(PROGRESS, {})
    for drill in DRILLS:
        if not progress.get(drill.name, {}).get("solved"):
            return drill
    # All solved: the one done longest ago.
    return min(DRILLS, key=lambda d: progress[d.name].get("last_solved", ""))


def cmd_start(args) -> int:
    drill = pick(args.drill)
    print("Measuring the real project, so the check has something to compare with...")
    base = measure(ROOT)
    if "error" in base:
        print("The real project does not run, so a drill can't be set up yet:\n\n" + textwrap.indent(base["error"], "  "))
        return 1
    make_copy()
    try:
        drill.plant(WORK)
    except Unavailable as problem:
        print(f"Drill {drill.name} can't be set up: {problem}. The project's code has moved on from the drill; "
              f"try another one.")
        return 1
    write_json(CURRENT, {"drill": drill.name, "started": time.time(), "hints": 0, "checks": 0, "baseline": base})
    number = DRILLS.index(drill) + 1
    print(f"\n{'=' * 92}\nDrill {number} of {len(DRILLS)}: {drill.title}   ({drill.level})\n{'=' * 92}\n")
    print(para(drill.brief))
    print(f"""
  Where to work
    cd exercise/work        a scratch copy of this project with one fault planted in it.
                            Your real project is untouched. Anything in the copy may be the
                            cause: code, settings (.env), documents, access rules, or the eval.

  Useful there
    make ingest             build the copy's index (needs the embedding model)
    make eval-retrieval     the retrieval eval; make compare-modes runs it three ways
    make docs               what the index made of each document
    make ask Q="..." AS=tech
    No models to hand? Put --fake after docqa:
        uv run python -m docqa --fake ingest
        uv run python -m docqa --fake eval retrieval
    Runboard shows the copy's runs under the solution "{EXERCISE_SOLUTION}".
    Running the same command in the real project gives you a healthy system to compare with.

  From this folder (not from exercise/work)
    make exercise-check     did you fix it? It says exactly what is still wrong, so running
                            it before you have looked for yourself gives a lot away.
    make exercise-hint      a nudge (three per drill; the check records how many you used)
    make exercise-solution  the cause and the fix
""")
    return 0


def cmd_hint(args) -> int:
    state = current()
    drill = find_drill(state["drill"])
    if state["hints"] >= len(drill.hints):
        print("That was the last hint. make exercise-solution shows the cause and the fix.\n")
        number = len(drill.hints)
    else:
        state["hints"] += 1
        write_json(CURRENT, state)
        number = state["hints"]
    for n, hint in enumerate(drill.hints[:number], 1):
        print(f"Hint {n} of {len(drill.hints)}")
        print(para(hint) + "\n")
    return 0


def debrief(drill: Drill) -> None:
    print("\n  What it was")
    print(para(drill.cause, "    "))
    print("\n  The fix")
    print(para(drill.fix, "    "))
    print("\n  What to take from it")
    print(para(drill.lesson, "    "))


def cmd_check(args) -> int:
    state = current()
    drill = find_drill(state["drill"])
    state["checks"] += 1
    write_json(CURRENT, state)
    results = judge_fix(drill, state["baseline"], measure(WORK))
    print(f"\nChecking drill: {drill.title}\n")
    for ok, sentence in results:
        print(f"  {'ok  ' if ok else 'NO  '} {sentence}")
    if not all(ok for ok, _ in results):
        print("\nNot fixed yet. The check uses the stand-in model server, so it reflects the copy as it is on "
              "disk right now; you do not need to re-ingest for it.")
        return 2
    minutes = max(1, round((time.time() - state["started"]) / 60))
    progress = read_json(PROGRESS, {})
    record = progress.setdefault(drill.name, {})
    record["solved"] = record.get("solved", 0) + 1
    record["best_minutes"] = min(minutes, record.get("best_minutes", minutes))
    record["fewest_hints"] = min(state["hints"], record.get("fewest_hints", state["hints"]))
    record["last_solved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(PROGRESS, progress)
    print(f"\nFixed, in {minutes} minute(s), with {state['hints']} hint(s) and {state['checks']} check(s).")
    debrief(drill)
    left = [d.name for d in DRILLS if not progress.get(d.name, {}).get("solved")]
    print("\n  Next: make exercise" + (f"   ({len(left)} not yet solved)" if left else
                                       "   (all solved; it will pick the one you did longest ago)"))
    return 0


def cmd_solution(args) -> int:
    state = current()
    drill = find_drill(state["drill"])
    progress = read_json(PROGRESS, {})
    progress.setdefault(drill.name, {})["shown"] = True
    write_json(PROGRESS, progress)
    print(f"\nDrill: {drill.title}")
    debrief(drill)
    print("\n  To see it for yourself, make the fix in exercise/work and run make exercise-check.\n"
          "  To try again from scratch another day: make exercise N=" + drill.name)
    return 0


def cmd_reset(args) -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    if CURRENT.exists():
        CURRENT.unlink()
    print("Scratch copy removed. Your record of solved drills is kept (exercise/progress.json).")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="uv run python tools/exercise.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="set up a drill")
    start.add_argument("drill", nargs="?", default="next", help="number, name, next or random")
    start.set_defaults(run=cmd_start)
    for name, run, text in (("list", cmd_list, "the drills and your record"), ("hint", cmd_hint, "the next hint"),
                            ("check", cmd_check, "check your fix"), ("solution", cmd_solution, "cause and fix"),
                            ("reset", cmd_reset, "remove the scratch copy")):
        commands.add_parser(name, help=text).set_defaults(run=run)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
