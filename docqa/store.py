"""The index: one SQLite file holding documents, chunks and their vectors.

At this size (hundreds to a few thousand chunks) everything is loaded into
memory and searched there, which keeps the search code readable. A larger
corpus would swap this file for a vector database; nothing outside this
module would change.
"""
from __future__ import annotations

import json
import sqlite3
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25
from .chunk import Chunk

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE docs (id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE chunks (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ord INTEGER, section TEXT, page INTEGER,
                     text TEXT, search_text TEXT, quoted INTEGER, vector BLOB);
"""


@dataclass
class Doc:
    id: str                    # path inside the corpus folder
    title: str
    kind: str
    doc_no: str = ""
    revision: str = ""
    effective: str = ""
    supersedes: list = field(default_factory=list)     # document numbers this one replaces
    amends: list = field(default_factory=list)         # [{"doc_no", "section"}] it changes part of
    superseded_by: str = ""                            # id of the document that replaced this one
    amended_by: list = field(default_factory=list)     # [{"by": id, "doc_no", "section"}]
    groups: list = field(default_factory=list)         # who may read it; empty = everyone
    duplicate_of: str = ""
    pages: int = 0
    chunks: int = 0
    warnings: list = field(default_factory=list)

    def readable_by(self, groups) -> bool:
        return not self.groups or bool(set(self.groups) & set(groups or []))

    def label(self) -> str:
        """One line saying what this document is and how current it is."""
        name = self.doc_no or self.title
        if self.revision:
            name += f" revision {self.revision}"
        bits = [name]
        if self.effective:
            bits.append(f"dated {self.effective}")
        return ", ".join(bits)


def write(path: Path, docs: list, chunks: list, vectors: list, meta: dict) -> None:
    """Replaces the index file. vectors is a list parallel to chunks, or empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    try:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
        db.executemany("INSERT INTO docs VALUES (?, ?)", [(d.id, json.dumps(d.__dict__)) for d in docs])
        rows = []
        for i, c in enumerate(chunks):
            blob = array("f", vectors[i]).tobytes() if vectors else None
            rows.append((c.id, c.doc_id, c.ord, c.section, c.page, c.text, c.search_text, int(c.quoted), blob))
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        db.commit()
    finally:
        db.close()
    tmp.replace(path)


class Index:
    """The loaded index, ready to search."""

    def __init__(self, docs: dict, chunks: list, vectors: list, meta: dict):
        self.docs, self.chunks, self.vectors, self.meta = docs, chunks, vectors, meta
        self.bm25 = BM25([c.search_text for c in chunks])
        self.position = {c.id: i for i, c in enumerate(chunks)}

    @property
    def has_vectors(self) -> bool:
        return bool(self.vectors)

    @classmethod
    def load(cls, path: Path) -> "Index":
        if not path.is_file():
            raise FileNotFoundError(f"no index at {path}: run `uv run python -m docqa ingest` first")
        db = sqlite3.connect(path)
        try:
            meta = {k: json.loads(v) for k, v in db.execute("SELECT key, value FROM meta")}
            docs = {i: Doc(**json.loads(body)) for i, body in db.execute("SELECT id, body FROM docs")}
            chunks, vectors = [], []
            for row in db.execute("SELECT id, doc_id, ord, section, page, text, search_text, quoted, vector "
                                  "FROM chunks ORDER BY doc_id, ord"):
                chunks.append(Chunk(row[0], row[1], row[2], row[3], row[4], row[5], row[6], bool(row[7])))
                if row[8] is not None:
                    vector = array("f")
                    vector.frombytes(row[8])
                    vectors.append(vector)
        finally:
            db.close()
        if len(vectors) != len(chunks):
            vectors = []
        return cls(docs, chunks, vectors, meta)
