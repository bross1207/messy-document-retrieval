"""Chunking: cuts a document's blocks into passages small enough to retrieve.

Rules, in order of importance:
  - a chunk never crosses a top-level section, so its heading describes it
  - a table row is never cut, and rows of one table stay together in groups
  - quoted email history is kept apart from the message that quotes it
  - prose is packed up to about `max_words` words; the last sentence of a
    chunk is repeated at the start of the next so a fact on the boundary
    is findable from either side

Each chunk carries two texts. `text` is what a person (and the model) sees.
`search_text` is what gets indexed: the same text with the document title
and section path in front, plus hints such as turbine ranges written out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ROWS_PER_CHUNK = 8


@dataclass
class Chunk:
    id: str
    doc_id: str
    ord: int
    section: str
    page: int
    text: str
    search_text: str
    quoted: bool = False


def _words(text: str) -> int:
    return len(text.split())


def _last_sentence(text: str, limit: int = 30) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    last = sentences[-1] if sentences else ""
    return last if 3 <= _words(last) <= limit else ""


_RANGE = re.compile(r"\bT-?(\d{2})\s*(?:to|through|thru|-|–)\s*T-?(\d{2})\b")


def search_hints(text: str) -> str:
    """Extra words to index that the text implies but does not spell out.
    "T10 to T18" should be found by a question about T15, so ranges of
    turbine numbers are written out. This is the place for other
    corpus-specific expansions (aliases, old part numbers)."""
    hints = []
    for match in _RANGE.finditer(text):
        low, high = int(match.group(1)), int(match.group(2))
        if low < high <= low + 40:
            hints.append(" ".join(f"T{n:02d}" for n in range(low, high + 1)))
    return " ".join(hints)


def _split_long(text: str, max_words: int) -> list:
    """A paragraph longer than a chunk is cut at sentence ends."""
    if _words(text) <= max_words:
        return [text]
    pieces, current = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and _words(" ".join(current)) + _words(sentence) > max_words:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(doc_id: str, title: str, blocks: list, max_words: int = 160) -> list:
    chunks = []
    path = []                         # heading stack: [(level, text)]
    parts, words, rows = [], 0, 0     # the chunk being filled
    page, quoted, table, fresh = 0, False, 0, True

    def section() -> str:
        return " > ".join(text for _, text in path)

    def flush(carry: bool = False):
        nonlocal parts, words, rows, fresh
        text = "\n".join(parts).strip()
        if text and not fresh:
            sec = section()
            label = f"{title} | {sec}" if sec else title
            if quoted:
                label += " | quoted earlier message, not the latest word"
            search = f"{label}\n{text}\n{search_hints(text)}".strip()
            shown = f"[Quoted earlier message]\n{text}" if quoted else text
            chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, len(chunks) + 1, sec, page,
                                shown, search, quoted))
        tail = _last_sentence(parts[-1]) if carry and parts else ""
        parts, words, rows, fresh = ([tail] if tail else []), _words(tail), 0, True

    for block in blocks:
        if block.kind == "heading":
            flush()
            while path and path[-1][0] >= block.level:
                path.pop()
            path.append((block.level, block.text))
            quoted, table = block.quoted, 0
            continue
        if block.quoted != quoted:
            flush()
            quoted = block.quoted
        pieces = [block.text] if block.kind == "row" else _split_long(block.text, max_words)
        for piece in pieces:
            size = _words(piece)
            if block.kind == "row":
                if (rows and block.table != table) or rows >= ROWS_PER_CHUNK or (not fresh and words + size > max_words):
                    flush()
                rows, table = rows + 1, block.table
            elif not fresh and words + size > max_words:
                flush(carry=rows == 0)
            if fresh:
                page, fresh = block.page, False
            parts.append(piece)
            words += size
    flush()
    return chunks
