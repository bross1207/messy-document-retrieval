"""Retrieval: the passages most likely to answer a question, for one user.

    access     passages the user may not read are removed before any search,
               so restricted text can't reach the ranking, the prompt or the
               trace
    current    superseded documents are left out (unless asked for)
    keyword    BM25: exact words, part numbers, document numbers
    vector     embedding similarity: the same meaning in different words
    fuse       reciprocal rank fusion - a passage ranked well by either
               method rises, without having to compare their scores
    spread     at most a few passages per document
    amend      if a chosen passage is in a section that a later document
               changes, the best passage of that later document is added,
               so the model sees the change next to what it changes

Each stage is a step in the Runboard trace with the ranked list it produced.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import observe

RRF_K = 60
MODES = ("hybrid", "keyword", "vector")


@dataclass
class Hit:
    chunk: object
    score: float
    keyword_rank: int = 0      # 1 = best; 0 = not found by that method
    vector_rank: int = 0
    note: str = ""


def _touches(section_path: str, number: str) -> bool:
    """Is a passage inside section `number` ("4.2") of its document? An
    amendment with no section number touches the whole document."""
    if not number:
        return True
    return any(part.split(" ")[0].rstrip(".") in (number,) or part.startswith(number + ".")
               for part in section_path.split(" > "))


def _top(scores: list, allowed: list, limit: int) -> list:
    """Positions of the best-scoring allowed chunks, best first; zero scores are dropped."""
    ranked = sorted((i for i in allowed if scores[i] > 0), key=lambda i: scores[i], reverse=True)
    return ranked[:limit]


def search(index, client, settings, query: str, groups=None, mode: str = "hybrid", k: int = 0,
           include_superseded: bool = False) -> list:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    k = k or settings.top_k
    with observe.step("retrieve", "retrieval", input=query) as outer:
        if mode != "keyword" and not index.has_vectors:
            if mode == "vector":
                raise RuntimeError("this index has no vectors: run ingest with an embedding model")
            observe.log("warn", "index has no vectors; using keyword search only")
            mode = "keyword"

        allowed, hidden, old = [], set(), set()
        for i, chunk in enumerate(index.chunks):
            doc = index.docs[chunk.doc_id]
            if not doc.readable_by(groups):
                hidden.add(doc.id)
            elif doc.superseded_by and not include_superseded:
                old.add(doc.id)
            else:
                allowed.append(i)

        keyword, vector = [], []
        if mode in ("hybrid", "keyword"):
            with observe.step("keyword search", "retrieval", input=query) as step:
                scores = index.bm25.scores(query)
                keyword = _top(scores, allowed, settings.candidates)
                step.output = observe.hits_summary([Hit(index.chunks[i], scores[i]) for i in keyword])
        if mode in ("hybrid", "vector"):
            q = client.embed([query], kind="query")[0]
            with observe.step("vector search", "retrieval", input=query) as step:
                scores = [0.0] * len(index.chunks)
                for i in allowed:
                    scores[i] = sum(a * b for a, b in zip(q, index.vectors[i]))
                vector = _top(scores, allowed, settings.candidates)
                step.output = observe.hits_summary([Hit(index.chunks[i], scores[i]) for i in vector])

        with observe.step("fuse and select", "other") as step:
            fused = {}
            for ranking, name in ((keyword, "keyword_rank"), (vector, "vector_rank")):
                for rank, i in enumerate(ranking, 1):
                    hit = fused.setdefault(i, Hit(index.chunks[i], 0.0))
                    hit.score += 1.0 / (RRF_K + rank)
                    setattr(hit, name, rank)
            ordered = sorted(fused.values(), key=lambda h: h.score, reverse=True)
            chosen, per_doc = [], {}
            for hit in ordered:
                if per_doc.get(hit.chunk.doc_id, 0) >= settings.max_per_doc:
                    continue
                per_doc[hit.chunk.doc_id] = per_doc.get(hit.chunk.doc_id, 0) + 1
                chosen.append(hit)
                if len(chosen) == k:
                    break
            # Bring in the documents that change what was chosen.
            added = []
            for hit in list(chosen):
                for change in index.docs[hit.chunk.doc_id].amended_by:
                    by = change["by"]
                    if not _touches(hit.chunk.section, change["section"]):
                        continue
                    if any(h.chunk.doc_id == by for h in chosen) or not index.docs[by].readable_by(groups):
                        continue
                    best = next((h for h in ordered if h.chunk.doc_id == by), None)
                    if best is None:
                        first = next((c for c in index.chunks if c.doc_id == by), None)
                        best = Hit(first, 0.0) if first else None
                    if best is not None:
                        target = index.docs[hit.chunk.doc_id]
                        best.note = f"added: changes {target.doc_no or target.title}" + (
                            f" section {change['section']}" if change["section"] else "")
                        chosen.append(best)
                        added.append(by)
            step.output = {"candidates": len(fused), "selected": observe.hits_summary(chosen, limit=20),
                           "added_for_amendments": added or None}

        outer.output = {
            "mode": mode, "returned": len(chosen),
            "documents_hidden_by_access": len(hidden), "superseded_documents_skipped": len(old),
            "top": observe.hits_summary(chosen, limit=5),
        }
        observe.metric(retrieved=len(chosen), hidden_by_access=len(hidden), superseded_skipped=len(old))
        return chosen
