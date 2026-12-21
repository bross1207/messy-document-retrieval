"""Command line.

    uv run python -m docqa check
    uv run python -m docqa ingest [--corpus DIR] [--keyword-only]
    uv run python -m docqa docs
    uv run python -m docqa ask "question" [--user tech] [--mode hybrid|keyword|vector] [-k N]
                                   [--retrieve-only] [--include-superseded]
    uv run python -m docqa eval retrieval|answers|all [--mode ...] [--only id,tag,...] [--judge]
    uv run python -m docqa eval judge [--no-rated]        how often the judge agrees with people

Put --fake before the command to use the built-in stand-in model server
(no models needed; see fake.py). It keeps its own index in index-fake/.
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from . import answer as answering
from . import judge as judging
from . import config, evaluate, ingest, observe, otel, retrieve
from .llm import Client, LLMError
from .store import Index


def _wrap(text: str, indent: str = "  ") -> str:
    return "\n".join(textwrap.fill(line, 96, initial_indent=indent, subsequent_indent=indent) or indent.rstrip()
                     for line in text.splitlines())


def cmd_check(settings, client, args) -> int:
    ok = True
    print(f"model server   {settings.llm_base_url}")
    try:
        models = client.list_models()
    except LLMError as e:
        print(f"  NOT REACHABLE: {e}")
        return 1
    for label, name in (("answer model", settings.model), ("embedding model", settings.embed_model)):
        if not name:
            print(f"  {label:16} (none: keyword search only)")
            continue
        present = any(m == name or m.split(":")[0] == name for m in models)
        ok &= present
        print(f"  {label:16} {name:28} {'ok' if present else 'MISSING - run: ollama pull ' + name}")
    # The judge is only needed for `eval --judge` and `eval judge`, so a
    # missing one is reported without failing the check.
    try:
        judge_models = models if not settings.judge_base_url else client.list_models(settings.judge_base_url)
        have = any(m == settings.judge_model or m.split(":")[0] == settings.judge_model for m in judge_models)
        note = "ok" if have else f"not pulled (only needed for judged evals) - run: ollama pull {settings.judge_model}"
    except LLMError as e:
        note = f"server not reachable: {e}"
    same = " (same model as the answer model: use a different one)" if settings.judge_model == settings.model else ""
    print(f"  {'judge model':16} {settings.judge_model:28} {note}{same}")
    print(f"  {'judge thinking':16} {settings.judge_think}")
    try:
        index = Index.load(settings.index_path)
        print(f"index          {settings.index_path}")
        print(f"  {sum(1 for d in index.docs.values() if not d.duplicate_of)} documents, {len(index.chunks)} chunks, "
              f"{'vectors from ' + index.meta.get('embed_model', '?') if index.has_vectors else 'no vectors'}, "
              f"built {index.meta.get('built_at', '?')}")
        if index.has_vectors and settings.embed_model and index.meta.get("embed_model") != settings.embed_model:
            ok = False
            print(f"  MISMATCH: built with {index.meta.get('embed_model')}, settings say {settings.embed_model}: re-run ingest")
    except FileNotFoundError:
        print(f"index          none yet - run: uv run python -m docqa ingest")
    print(f"runboard       {'on' if observe.enabled() else 'off (DOCQA_RUNBOARD=0)'}")
    print(f"opentelemetry  {otel.status()}")
    return 0 if ok else 1


def cmd_ingest(settings, client, args) -> int:
    corpus = args.corpus or settings.corpus_dir
    embed = not args.keyword_only and bool(settings.embed_model)
    with observe.run(f"Ingest {corpus}", operation="ingest", corpus=str(corpus), embed_model=settings.embed_model if embed else "none"):
        summary = ingest.build(settings, client, corpus, embed=embed)
    print(f"{summary['documents']} documents ({summary['duplicates']} duplicate, {summary['superseded']} superseded, "
          f"{summary['restricted']} restricted) -> {summary['chunks']} chunks, "
          f"{summary['vectors'] or 'no'} vectors, {summary['seconds']}s")
    for problem in summary["problems"]:
        print(f"  ! {problem}")
    print(f"index: {settings.index_path}")
    return 0


def cmd_docs(settings, client, args) -> int:
    index = Index.load(settings.index_path)
    for doc in sorted(index.docs.values(), key=lambda d: d.id):
        notes = []
        if doc.duplicate_of:
            notes.append(f"duplicate of {doc.duplicate_of}")
        if doc.superseded_by:
            notes.append(f"superseded by {doc.superseded_by}")
        for change in doc.amended_by:
            notes.append(f"changed by {change['by']}" + (f" (section {change['section']})" if change["section"] else ""))
        if doc.groups:
            notes.append("restricted to " + ", ".join(doc.groups))
        notes += doc.warnings
        print(f"{doc.id}\n    {doc.label()} | {doc.chunks} chunks" + "".join(f"\n    - {n}" for n in notes))
    return 0


def cmd_ask(settings, client, args) -> int:
    index = Index.load(settings.index_path)
    groups = settings.groups_of(args.user)
    with observe.run(args.question, operation="ask", user=args.user, mode=args.mode, model=settings.model,
                     embed_model=index.meta.get("embed_model") or "none") as rb:
        hits = retrieve.search(index, client, settings, args.question, groups, args.mode, args.k,
                               include_superseded=args.include_superseded)
        if args.retrieve_only:
            rb.set_outcome("RETRIEVED")
            for n, hit in enumerate(hits, 1):
                print(answering.source_header(index, hit, n))
                print(f"    score {hit.score:.4f}  keyword #{hit.keyword_rank or '-'}  vector #{hit.vector_rank or '-'}"
                      + (f"  {hit.note}" if hit.note else ""))
                print(_wrap(hit.chunk.text, "    | "))
            return 0
        result = answering.answer(index, client, args.question, hits)
        rb.set_outcome(result.outcome, observe.ASK_LEVELS.get(result.outcome))
    print(result.text)
    if result.sources and not result.abstained:
        print("\nSources:")
        for n, hit in enumerate(result.sources, 1):
            mark = "*" if n in result.citations else " "
            where = hit.chunk.doc_id + (f", page {hit.chunk.page}" if hit.chunk.page else "")
            print(f" {mark}[{n}] {where}" + (f" - {hit.chunk.section}" if hit.chunk.section else ""))
        print("  (* = cited in the answer)")
    for problem in result.problems:
        print(f"  ! {problem}")
    print(f"\n{result.outcome}")
    return 0


def _print_eval(kind: str, report: dict) -> None:
    summary = report["summary"]
    print(f"\n== {kind} eval ==")
    for row in report["cases"]:
        extra = f"  rank {row['rank']}" if kind == "retrieval" and row.get("rank") else ""
        why = ("  <- " + "; ".join(row["failures"])) if row["failures"] else ""
        print(f"  {'pass' if row['passed'] else 'FAIL'}  {row['id']:26}{extra}{why}")
    keep = [k for k in summary if k not in ("by_tag", "results_file", "targets_met")]
    print("  " + "  ".join(f"{k}={summary[k]}" for k in keep))
    print("  by tag: " + "  ".join(f"{t} {v}" for t, v in summary["by_tag"].items()))
    print(f"  targets {'MET' if summary['targets_met'] else 'MISSED'}   results: {summary['results_file']}")


def cmd_eval(settings, client, args) -> int:
    if args.what == "judge":
        return cmd_eval_judge(settings, client, args)
    index = Index.load(settings.index_path)
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    ok = True
    if args.what in ("retrieval", "all"):
        report = evaluate.run_retrieval(index, client, settings, args.mode, only)
        _print_eval("retrieval", report)
        ok &= report["summary"]["targets_met"]
    if args.what in ("answers", "all"):
        judge_client = judging.client_for(settings, Client) if args.judge else None
        report = evaluate.run_answers(index, client, settings, args.mode, only, judge_client)
        _print_eval("answers", report)
        if args.judge:
            _print_judged(report)
        ok &= report["summary"]["targets_met"]
    return 0 if ok else 2


def _print_judged(report: dict) -> None:
    """The judge's reasons for what it failed, and where it and the rules part ways."""
    for row in report["cases"]:
        verdict = row.get("judge") or {}
        for name in ("grounded", "correct"):
            if verdict.get(name) == "fail":
                print(f"  judge, {row['id']}, not {name}: {verdict.get(name + '_reason')}")
    summary = report["summary"]
    for key, meaning in (("rules_passed_judge_failed", "the rules passed these and the judge did not"),
                         ("rules_failed_judge_passed", "the rules failed these and the judge had no complaint")):
        if summary.get(key):
            print(f"  {meaning}: {', '.join(summary[key])}")
    print("  A judge verdict is only worth what `uv run python -m docqa eval judge` says about the judge.")


def cmd_eval_judge(settings, client, args) -> int:
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    report = evaluate.run_judge_agreement(Client, settings, include_rated=not args.no_rated, only=only)
    summary = report["summary"]
    print("\n== judge agreement ==")
    for row in report["cases"]:
        why = ("  <- " + "; ".join(row["failures"])) if row["failures"] else ""
        print(f"  {'agree' if row['passed'] else 'DIFFER'}  {row['id']:28}{why}")
        if row["failures"]:
            verdict = row["judge"]
            print(f"          judge said grounded={verdict['grounded']} ({verdict['grounded_reason']}); "
                  f"correct={verdict['correct']} ({verdict['correct_reason']})")
            if row["note"]:
                print(f"          the person's note: {row['note']}")
    keep = [k for k in summary if k not in ("by_tag", "results_file", "targets_met")]
    print("  " + "  ".join(f"{k}={summary[k]}" for k in keep))
    target = evaluate.TARGETS["judge"]
    print(f"  target: agreement >= {target['agreement']} on at least {target['min_cases']} graded answers: "
          f"{'MET' if summary['targets_met'] else 'MISSED'}   results: {summary['results_file']}")
    return 0 if summary["targets_met"] else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="uv run python -m docqa", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="use the built-in stand-in model server")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("ingest")
    p.add_argument("--corpus")
    p.add_argument("--keyword-only", action="store_true", help="skip embeddings")
    sub.add_parser("docs")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--user", default="tech")
    p.add_argument("--mode", default="hybrid", choices=retrieve.MODES)
    p.add_argument("-k", type=int, default=0)
    p.add_argument("--retrieve-only", action="store_true", help="show what was retrieved; don't call the answer model")
    p.add_argument("--include-superseded", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("what", choices=("retrieval", "answers", "all", "judge"))
    p.add_argument("--mode", default="hybrid", choices=retrieve.MODES)
    p.add_argument("--only", help="comma-separated case ids or tags")
    p.add_argument("--judge", action="store_true", help="also grade each answer with the judge model")
    p.add_argument("--no-rated", action="store_true",
                   help="eval judge: use only the labelled cases, not the runs rated in Runboard")
    args = parser.parse_args(argv)

    settings = config.load()
    server = None
    if args.fake:
        from . import fake
        server, url = fake.start()
        settings.llm_base_url = settings.embed_base_url = url
        settings.model, settings.embed_model = fake.CHAT_MODEL, fake.EMBED_MODEL
        settings.judge_model, settings.judge_base_url = fake.JUDGE_MODEL, ""
        settings.embed_query_prefix = settings.embed_doc_prefix = ""
        settings.index_dir = config.ROOT / "index-fake"
    client = Client(settings)
    try:
        return {"check": cmd_check, "ingest": cmd_ingest, "docs": cmd_docs, "ask": cmd_ask,
                "eval": cmd_eval}[args.command](settings, client, args)
    except (LLMError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
