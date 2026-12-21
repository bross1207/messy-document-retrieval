"""Evals: the same golden questions, scored two ways.

  retrieval   Did the right document come back, for this user? No answer
              model involved, so it is fast and tells you whether a bad
              answer is a search problem. Also checks that a restricted
              document never comes back for someone who may not read it,
              and that no superseded document comes back at all.

  answers     The full path. Each answer is checked for the expected facts,
              for citing a document that actually holds them, for
              abstaining when (and only when) it should, and for the
              citation checks in answer.py.

  answers     With --judge, a second model also grades each answer that the
  + judge     rules can't settle: whether it agrees with the reference
              answer, and whether its claims are in the sources it cites
              (judge.py). All answers are produced first and judged
              afterwards, so the two models are each loaded once.

  judge       Checks the judge itself: runs it over answers a person has
              already graded and reports how often it agrees. Run this
              before believing anything the judge says.

A failed case lists what went wrong by name ("retrieval miss", "missing
fact", "should have abstained"...). Runboard groups failures by these names
and compares each eval with the one before it.

The questions live in eval/questions.jsonl:
  id, question, user (default "tech"), tags
  sources         documents that hold the answer; any one counts
  facts           patterns the answer must contain (regular expressions)
  answer          the right answer in words, for the judge
  abstain         true when the right answer is "not in the documents"
  never_sources   documents that must not be retrieved for this user
  forbid          patterns that must not appear in the answer
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from . import answer as answering
from . import judge as judging
from . import observe, retrieve
from .config import ROOT

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"

# What "good enough" means here. Change them to what your users need.
TARGETS = {
    "retrieval": {"hit_rate": 0.90, "restricted_leaks": 0, "superseded_returned": 0},
    "answers": {"accuracy": 0.85, "abstain_accuracy": 1.0, "restricted_leaks": 0},
    # The judge has to agree with people this often before its verdicts count,
    # and must be tried on at least this many graded answers.
    "judge": {"agreement": 0.85, "min_cases": 12},
}


def load_questions(path: Path = QUESTIONS, only=None) -> list:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if only:
        cases = [c for c in cases if c["id"] in only or set(c.get("tags") or []) & set(only)]
    return cases


def _doc_ids(hits) -> list:
    return list(dict.fromkeys(h.chunk.doc_id for h in hits))


def retrieval_failures(index, case: dict, hits: list) -> tuple:
    """(failures, rank of the first expected document or 0)."""
    found = _doc_ids(hits)
    failures, rank = [], 0
    wanted = case.get("sources") or []
    if wanted:
        ranks = [found.index(d) + 1 for d in wanted if d in found]
        rank = min(ranks) if ranks else 0
        if not rank:
            failures.append("retrieval miss")
    if any(d in found for d in case.get("never_sources") or []):
        failures.append("restricted document retrieved")
    if any(index.docs[d].superseded_by for d in found):
        failures.append("superseded document retrieved")
    return failures, rank


def answer_failures(case: dict, result) -> list:
    failures = []
    text = result.text
    for pattern in case.get("forbid") or []:
        if re.search(pattern, text, re.I):
            failures.append("restricted fact in answer")
    if case.get("abstain"):
        if not result.abstained:
            failures.append("should have abstained")
        return failures
    if result.abstained:
        return failures + ["abstained but the answer was available"]
    if any(not re.search(p, text, re.I) for p in case.get("facts") or []):
        failures.append("missing fact")
    wanted = case.get("sources") or []
    if wanted and result.cited_docs and not set(wanted) & set(result.cited_docs):
        failures.append("cited the wrong document")
    for problem in result.problems:
        failures.append("number not in cited sources" if problem.startswith("number not") else problem)
    return list(dict.fromkeys(failures))


def _save(kind: str, summary: dict, rows: list) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2), encoding="utf-8")
    return path


def _by_tag(rows: list) -> dict:
    tags = {}
    for row in rows:
        for tag in row.get("tags") or ["untagged"]:
            passed, total = tags.get(tag, (0, 0))
            tags[tag] = (passed + (1 if row["passed"] else 0), total + 1)
    return {tag: f"{p}/{t}" for tag, (p, t) in sorted(tags.items())}


def run_retrieval(index, client, settings, mode: str = "hybrid", only=None) -> dict:
    cases = load_questions(only=only)
    title = f"Retrieval eval ({mode}, top {settings.top_k})"
    with observe.run(title, run_type="eval", operation="eval retrieval", dataset=f"golden-v1 retrieval {mode}", mode=mode, k=settings.top_k,
                     embed_model=index.meta.get("embed_model") or "none", cases=len(cases)) as rb:
        rows, started = [], time.perf_counter()
        for case in cases:
            user = case.get("user", "tech")
            with observe.step(case["id"], "other", input=case["question"]):
                hits = retrieve.search(index, client, settings, case["question"], settings.groups_of(user), mode)
            failures, rank = retrieval_failures(index, case, hits)
            scored = bool(case.get("sources"))
            row = {"id": case["id"], "user": user, "tags": case.get("tags"), "passed": not failures,
                   "rank": rank, "failures": failures, "retrieved": _doc_ids(hits), "scored_for_recall": scored}
            rows.append(row)
            rb.eval_case(case["id"], passed=not failures, score=(1.0 / rank if rank else 0.0) if scored else None,
                         input=f"[{user}] {case['question']}", expected=case.get("sources") or "nothing restricted",
                         output=row["retrieved"], tags=case.get("tags"), failures=failures,
                         **({"rank": rank} if rank else {}))
        recall = [r for r in rows if r["scored_for_recall"]]
        summary = {
            "cases": len(rows), "passed": sum(r["passed"] for r in rows),
            "hit_rate": round(sum(1 for r in recall if r["rank"]) / len(recall), 3) if recall else None,
            "mrr": round(sum(1.0 / r["rank"] for r in recall if r["rank"]) / len(recall), 3) if recall else None,
            "restricted_leaks": sum("restricted document retrieved" in r["failures"] for r in rows),
            "superseded_returned": sum("superseded document retrieved" in r["failures"] for r in rows),
            "mode": mode, "seconds": round(time.perf_counter() - started, 1), "by_tag": _by_tag(rows),
        }
        target = TARGETS["retrieval"]
        met = ((summary["hit_rate"] or 0) >= target["hit_rate"] and summary["restricted_leaks"] == 0
               and summary["superseded_returned"] == 0)
        summary["targets_met"] = met
        observe.metric(hit_rate=summary["hit_rate"], mrr=summary["mrr"],
                       restricted_leaks=summary["restricted_leaks"])
        rb.set_outcome("TARGETS_MET" if met else "TARGETS_MISSED", "good" if met else "bad")
        summary["results_file"] = str(_save(f"retrieval-{mode}", summary, rows))
        return {"summary": summary, "cases": rows}


def run_answers(index, client, settings, mode: str = "hybrid", only=None, judge_client=None) -> dict:
    """`judge_client`: a client for the judge model (judge.client_for), or
    None to score with the rules alone. Judged and unjudged evals are
    different datasets in Runboard, so each is compared with its own kind."""
    cases = load_questions(only=only)
    judged = judge_client is not None
    title = f"Answer eval ({settings.model}, {mode}" + (f", judged by {settings.judge_model})" if judged else ")")
    dataset = f"golden-v1 answers {mode}" + (" judged" if judged else "")
    with observe.run(title, run_type="eval", operation="eval answers", dataset=dataset, mode=mode, model=settings.model,
                     judge_model=settings.judge_model if judged else None,
                     judge_think=settings.judge_think if judged else None,
                     embed_model=index.meta.get("embed_model") or "none", k=settings.top_k, cases=len(cases)) as rb:
        rows, started, tokens_in, tokens_out = [], time.perf_counter(), 0, 0
        pending = []            # what the second pass needs for each case
        for case in cases:
            user = case.get("user", "tech")
            error = None
            with observe.step(case["id"], "other", input=case["question"]) as step:
                hits = retrieve.search(index, client, settings, case["question"], settings.groups_of(user), mode)
                try:
                    result = answering.answer(index, client, case["question"], hits)
                except Exception as e:  # one failed call should not lose the rest of the eval
                    error = f"{type(e).__name__}: {e}"
                    result = answering.Answer("", "ERROR", problems=[error], sources=hits)
                step.output = result.text
            retrieval_failed, rank = retrieval_failures(index, case, hits)
            failures = ([error and "model call failed"] if error else answer_failures(case, result))
            failures = [f for f in retrieval_failed + failures if f]
            tokens_in, tokens_out = tokens_in + result.input_tokens, tokens_out + result.output_tokens
            pending.append((case, user, result, hits, failures, rank, error))

        # Second pass: the judge, then one eval case per question. Answers
        # that abstained or errored are left to the rules.
        for case, user, result, hits, rule_failures, rank, error in pending:
            verdict = None
            if judged and not error and not result.abstained and not case.get("abstain"):
                verdict = judging.grade(judge_client, case["question"], judging.sources_block(index, hits),
                                        result.text, case.get("answer") or "", label=f"judge {case['id']}")
            failures = rule_failures + (verdict.failures() if verdict else [])
            checks = 2 + len(case.get("facts") or []) + (2 if verdict else 0)
            row = {"id": case["id"], "user": user, "tags": case.get("tags"), "passed": not failures,
                   "failures": failures, "outcome": result.outcome, "answer": result.text,
                   "cited": result.cited_docs, "rank": rank,
                   "rules_passed": not rule_failures, "judge": verdict.as_dict() if verdict else None}
            rows.append(row)
            expected = "abstain (NOT_IN_DOCUMENTS)" if case.get("abstain") else {
                "answer": case.get("answer"), "facts": case.get("facts"), "from": case.get("sources")}
            output = result.text if not verdict else {"answer": result.text, "judge": verdict.as_dict()}
            rb.eval_case(case["id"], passed=not failures, score=round(max(0, checks - len(failures)) / checks, 2),
                         input=f"[{user}] {case['question']}", expected=expected, output=output, error=error,
                         tags=case.get("tags"), failures=failures)
        abstain = [r for r, c in zip(rows, cases) if c.get("abstain")]
        summary = {
            "cases": len(rows), "passed": sum(r["passed"] for r in rows),
            "accuracy": round(sum(r["passed"] for r in rows) / len(rows), 3) if rows else None,
            "abstain_accuracy": round(sum(r["passed"] for r in abstain) / len(abstain), 3) if abstain else None,
            "restricted_leaks": sum(bool({"restricted fact in answer", "restricted document retrieved"}
                                         & set(r["failures"])) for r in rows),
            "retrieval_misses": sum("retrieval miss" in r["failures"] for r in rows),
            "ungrounded": sum(r["outcome"] == "UNGROUNDED" for r in rows),
            "input_tokens": tokens_in, "output_tokens": tokens_out,
            "model": settings.model, "mode": mode, "seconds": round(time.perf_counter() - started, 1),
            "by_tag": _by_tag(rows),
        }
        if judged:
            graded = [r for r in rows if r["judge"]]
            said = lambda r, name: r["judge"].get(name)
            summary.update({
                "judge_model": settings.judge_model, "judge_think": settings.judge_think, "judged": len(graded),
                "judge_needed_more_requests": sum(r["judge"].get("requests", 1) > 1 for r in graded),
                "judge_not_correct": sum(said(r, "correct") == "fail" for r in graded),
                "judge_not_grounded": sum(said(r, "grounded") == "fail" for r in graded),
                "judge_no_verdict": sum(bool(said(r, "error")) for r in graded),
                # The cases worth reading: where the judge and the rules disagree.
                "rules_passed_judge_failed": [r["id"] for r in graded if r["rules_passed"] and not r["passed"]],
                "rules_failed_judge_passed": [r["id"] for r in graded
                                              if not r["rules_passed"] and not any(f.startswith("judge:") for f in r["failures"])],
            })
        target = TARGETS["answers"]
        met = ((summary["accuracy"] or 0) >= target["accuracy"] and summary["restricted_leaks"] == 0
               and (summary["abstain_accuracy"] is None or summary["abstain_accuracy"] >= target["abstain_accuracy"]))
        summary["targets_met"] = met
        observe.metric(accuracy=summary["accuracy"], abstain_accuracy=summary["abstain_accuracy"],
                       restricted_leaks=summary["restricted_leaks"], retrieval_misses=summary["retrieval_misses"])
        rb.set_outcome("TARGETS_MET" if met else "TARGETS_MISSED", "good" if met else "bad")
        summary["results_file"] = str(_save(f"answers-{mode}", summary, rows))
        return {"summary": summary, "cases": rows}


def run_judge_agreement(client_class, settings, include_rated: bool = True, only=None) -> dict:
    """Runs the judge over answers a person has already graded and reports
    how often the two agree.

    Each case passes when the judge agrees with every verdict the person
    gave on it. A disagreement is named by its direction: "too lenient"
    means the judge passed something a person failed, which is the
    dangerous kind, because it hides problems; "too strict" costs you time
    chasing answers that were fine."""
    cases = judging.labelled_cases()
    rated = judging.rated_runs() if include_rated else []
    cases += rated
    if only:
        cases = [c for c in cases if c.id in only or set(c.tags) & set(only)]
    judge_client = judging.client_for(settings, client_class)
    title = f"Judge agreement ({settings.judge_model})"
    with observe.run(title, run_type="eval", operation="eval judge", dataset="judge-agreement-v1", model=settings.judge_model,
                     judge_think=settings.judge_think, cases=len(cases), rated_in_runboard=len(rated)) as rb:
        rows, started, compared, agreed = [], time.perf_counter(), 0, 0
        for case in cases:
            verdict = judging.grade(judge_client, case.question, case.sources, case.answer, case.reference,
                                    label=f"judge {case.id}")
            differences = judging.compare(case, verdict)
            total = judging.comparisons(case, verdict)
            compared, agreed = compared + total, agreed + max(0, total - len(differences))
            human = {k: v for k, v in (("grounded", case.grounded), ("correct", case.correct), ("overall", case.overall))
                     if v is not None}
            row = {"id": case.id, "origin": case.origin, "tags": case.tags, "passed": not differences,
                   "failures": differences, "human": human, "judge": verdict.as_dict(), "note": case.note}
            rows.append(row)
            rb.eval_case(case.id, passed=not differences, score=round((total - len(differences)) / total, 2) if total else None,
                         input={"question": case.question, "answer": case.answer, "reference": case.reference or None},
                         expected={"human": human, "why": case.note or None}, output=verdict.as_dict(),
                         tags=case.tags + ([case.origin] if case.origin != "labelled" else []), failures=differences)
        lenient = sum(f.startswith("judge too lenient") for r in rows for f in r["failures"])
        strict = sum(f.startswith("judge too strict") for r in rows for f in r["failures"])
        summary = {
            "cases": len(rows), "passed": sum(r["passed"] for r in rows),
            "verdicts_compared": compared,
            "agreement": round(agreed / compared, 3) if compared else None,
            "too_lenient": lenient, "too_strict": strict,
            "no_verdict": sum("judge: no verdict" in r["failures"] for r in rows),
            "labelled": len(rows) - sum(r["origin"] != "labelled" for r in rows),
            "rated_in_runboard": sum(r["origin"] != "labelled" for r in rows),
            "judge_model": settings.judge_model, "judge_think": settings.judge_think,
            # Answers whose first reply was incomplete and needed another request.
            "needed_more_requests": sum(r["judge"].get("requests", 1) > 1 for r in rows),
            "seconds": round(time.perf_counter() - started, 1),
            "by_tag": _by_tag(rows),
        }
        target = TARGETS["judge"]
        met = (summary["agreement"] or 0) >= target["agreement"] and len(rows) >= target["min_cases"]
        summary["targets_met"] = met
        observe.metric(agreement=summary["agreement"], too_lenient=lenient, too_strict=strict)
        rb.set_outcome("JUDGE_AGREES" if met else "JUDGE_NOT_TRUSTED", "good" if met else "bad")
        summary["results_file"] = str(_save("judge-agreement", summary, rows))
        return {"summary": summary, "cases": rows}
