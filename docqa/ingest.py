"""Ingest: corpus folder in, searchable index out.

    load      each file becomes blocks (documents.py)
    clean     page headers and footers are removed across the PDFs
    describe  document number, revision, date, what it replaces or changes
    resolve   exact copies are dropped; older revisions and withdrawn
              bulletins are marked as superseded; documents that change
              part of another are linked to it
    access    who may read each document (corpus/access.json)
    chunk     passages (chunk.py)
    embed     one vector per passage (skipped for keyword-only indexes)
    index     written to index/docs.db

Nothing is silently skipped: a file that can't be read, a page with no text
and a duplicate are all listed in the result and in the Runboard run.
"""
from __future__ import annotations

import fnmatch
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from . import documents, observe, store
from .chunk import chunk_document


def find_files(corpus: Path) -> tuple:
    """(files to load, files with no loader)."""
    known, unknown = [], []
    for path in sorted(p for p in corpus.rglob("*") if p.is_file()):
        if path.name.startswith(".") or path.name == "access.json":
            continue
        (known if path.suffix.lower() in documents.LOADERS else unknown).append(path)
    return known, unknown


def read_access(corpus: Path) -> list:
    try:
        return list(json.loads((corpus / "access.json").read_text(encoding="utf-8")).get("rules") or [])
    except (OSError, ValueError):
        return []


def groups_for(path: str, rules: list) -> list:
    groups = set()
    for rule in rules:
        if fnmatch.fnmatch(path, rule.get("path", "")):
            groups.update(rule.get("groups") or [])
    return sorted(groups)


def _looks_like_copy(path: str) -> bool:
    return bool(re.search(r"(^|/)copy of |\bcopy\b|\(\d+\)\.[a-z]+$", path.lower()))


def resolve(docs: list) -> None:
    """Works out which documents are current. Changes the Doc objects in place."""
    by_no = {}
    for doc in docs:
        if doc.doc_no and not doc.duplicate_of:
            by_no.setdefault(doc.doc_no, []).append(doc)
    # Several revisions of one document number: the newest is current.
    for same in by_no.values():
        if len(same) > 1:
            same.sort(key=lambda d: (d.effective, d.revision))
            for old in same[:-1]:
                old.superseded_by = same[-1].id
    # "Supersedes: X" withdraws every revision of X.
    for doc in docs:
        for number in doc.supersedes:
            for old in by_no.get(number, []):
                if old is not doc:
                    old.superseded_by = doc.id
    # "Amends: X section n" changes part of the current X without replacing it.
    for doc in docs:
        if doc.superseded_by or doc.duplicate_of:
            continue
        for change in doc.amends:
            for target in by_no.get(change["doc_no"], []):
                if not target.superseded_by:
                    target.amended_by.append({"by": doc.id, "doc_no": doc.doc_no, "section": change["section"]})


def build(settings, client=None, corpus: Path = None, embed: bool = True) -> dict:
    """Builds the index and returns a summary. Reports to the open Runboard run."""
    corpus = Path(corpus or settings.corpus_dir)
    started = time.perf_counter()
    files, unknown = find_files(corpus)
    if not files:
        raise FileNotFoundError(f"no documents found in {corpus}")
    problems = [f"{p.relative_to(corpus).as_posix()}: no loader for {p.suffix or 'this file type'}" for p in unknown]

    raws = []
    for path in files:
        rel = path.relative_to(corpus).as_posix()
        with observe.step(f"load {rel}", "tool", input=rel) as step:
            try:
                raw = documents.load(path, corpus)
            except Exception as e:  # one bad file must not stop the rest
                problems.append(f"{rel}: could not be read ({type(e).__name__}: {e})")
                step.output = {"error": str(e)}
                observe.log("error", problems[-1])
                continue
            raws.append(raw)
            step.output = {"kind": raw.kind, "pages": raw.pages or None, "warnings": raw.warnings or None}

    with observe.step("clean", "other") as step:
        pdfs = [r for r in raws if r.kind == "pdf"]
        removed = documents.remove_boilerplate(pdfs)
        for raw in pdfs:
            documents.pdf_blocks(raw)
        step.output = {"header_footer_lines_removed": removed}

    with observe.step("describe and resolve", "other") as step:
        rules = read_access(corpus)
        docs, raw_of, seen = [], {}, {}
        for raw in sorted(raws, key=lambda r: (_looks_like_copy(r.path), r.path)):
            info = documents.describe(raw)
            doc = store.Doc(id=raw.path, title=raw.title, kind=raw.kind, pages=raw.pages,
                            warnings=list(raw.warnings), groups=groups_for(raw.path, rules), **info)
            print_of = raw.fingerprint()
            if not raw.blocks:
                doc.warnings.append("no text could be extracted")
            elif print_of in seen:
                doc.duplicate_of = seen[print_of]
            else:
                seen[print_of] = doc.id
            docs.append(doc)
            raw_of[doc.id] = raw
        docs.sort(key=lambda d: d.id)
        resolve(docs)
        step.output = {
            "duplicates": {d.id: d.duplicate_of for d in docs if d.duplicate_of} or None,
            "superseded": {d.id: d.superseded_by for d in docs if d.superseded_by} or None,
            "amended": {d.id: [a["by"] for a in d.amended_by] for d in docs if d.amended_by} or None,
            "restricted": {d.id: d.groups for d in docs if d.groups} or None,
        }

    with observe.step("chunk", "other") as step:
        chunks = []
        for doc in docs:
            if doc.duplicate_of:
                continue
            made = chunk_document(doc.id, doc.title, raw_of[doc.id].blocks, settings.chunk_words)
            doc.chunks = len(made)
            chunks.extend(made)
        sizes = sorted(len(c.text.split()) for c in chunks) or [0]
        step.output = {"chunks": len(chunks), "median_words": sizes[len(sizes) // 2], "largest_words": sizes[-1]}

    vectors = []
    if embed and settings.embed_model:
        vectors = client.embed([c.search_text for c in chunks], kind="document")

    with observe.step("write index", "other") as step:
        meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "corpus": str(corpus), "embed_model": settings.embed_model if vectors else "",
                "dimensions": len(vectors[0]) if vectors else 0}
        store.write(settings.index_path, docs, chunks, vectors, meta)
        step.output = {"path": str(settings.index_path), **meta}

    for doc in docs:
        for warning in doc.warnings:
            problems.append(f"{doc.id}: {warning}")
    summary = {
        "files": len(files) + len(unknown),
        "documents": sum(1 for d in docs if not d.duplicate_of),
        "duplicates": sum(1 for d in docs if d.duplicate_of),
        "superseded": sum(1 for d in docs if d.superseded_by),
        "restricted": sum(1 for d in docs if d.groups),
        "chunks": len(chunks),
        "vectors": len(vectors),
        "problems": problems,
        "seconds": round(time.perf_counter() - started, 2),
    }
    observe.metric(**{k: v for k, v in summary.items() if isinstance(v, (int, float))}, problems=len(problems))
    for problem in problems:
        observe.log("warn", problem)
    if not vectors:
        observe.log("info", "keyword-only index: no embedding model was used")
    observe.set_outcome("INDEXED_WITH_WARNINGS" if problems else "INDEXED", "warn" if problems else "good")
    return summary
