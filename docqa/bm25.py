"""Keyword search: BM25 over the chunks, in plain Python.

The tokenizer does the work that matters for messy text:
  - part numbers and document numbers stay whole ("sb-2025-03", "yb-2210-w")
    and are also indexed by their pieces, so "2210" still finds the washer
  - "T-14" and "T14" meet in the middle ("t14")
  - a digit sitting between letters is treated as a likely OCR mistake and
    the corrected word is indexed too ("gearb0x" also as "gearbox",
    "b1ade" as "blade", "recornmended" as "recommended"); the original
    stays, since it might be right
  - a trailing plural s is dropped
"""
from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
_AS_L = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "b"})
_AS_I = str.maketrans({"0": "o", "1": "i", "5": "s", "8": "b"})
_BETWEEN_LETTERS = re.compile(r"(?<=[a-z])[0158]+(?=[a-z])")
_TRAILING = re.compile(r"^([a-z]{2,})([01])$")
STOPWORDS = frozenset("""a an and are as at be but by for from has have how i if in is it its of on or
that the their then there these this to was what when where which who will with you your do does can
should must we our any all per not""".split())


def _ocr_variants(token: str) -> set:
    """Other words this token may have been before OCR got to it."""
    out = set()
    if token.isalnum() and not token.isalpha() and not token.isdigit():
        for table in (_AS_L, _AS_I):                    # a 1 can be an l or an i
            out.add(_BETWEEN_LETTERS.sub(lambda m: m.group(0).translate(table), token))
            match = _TRAILING.match(token)
            if match:                                    # "oi1" -> "oil"
                out.add(match.group(1) + match.group(2).translate(table))
    if token.isalpha() and "rn" in token and len(token) > 5:
        out.add(token.replace("rn", "m"))               # "recornmended": m read as rn
    out.discard(token)
    return out


def _stem(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss") and token[:-1].isalpha():
        return token[:-1]
    return token


def tokenize(text: str, ocr: bool = True) -> list:
    """Tokens for indexing or for a query. With ocr=True (documents), likely
    OCR misreadings also produce their corrected form."""
    out = []
    for raw in _TOKEN.findall(text.lower().replace("·", " ")):
        forms = {raw}
        if any(sep in raw for sep in "-./"):
            pieces = [p for p in re.split(r"[-./]", raw) if p]
            forms.update(pieces)
            if len(pieces) == 2 and len(pieces[0]) <= 2 and pieces[0].isalpha() and pieces[1].isdigit():
                forms.add("".join(pieces))                      # t-14 -> t14
        if ocr:
            for form in list(forms):
                forms.update(_ocr_variants(form))
        for form in forms:
            if form in STOPWORDS:
                continue
            out.append(_stem(form))
    return out


class BM25:
    def __init__(self, texts: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = []
        self.df = {}
        for text in texts:
            counts = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            self.docs.append((counts, sum(counts.values())))
            for token in counts:
                self.df[token] = self.df.get(token, 0) + 1
        self.n = len(self.docs)
        self.avg_len = (sum(length for _, length in self.docs) / self.n) if self.n else 0.0

    def idf(self, token: str) -> float:
        df = self.df.get(token, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5)) if df else 0.0

    def scores(self, query: str) -> list:
        """One score per indexed text, in index order. 0 means no query word matched."""
        terms = set(tokenize(query, ocr=False))
        out = []
        for counts, length in self.docs:
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                    score += self.idf(term) * tf * (self.k1 + 1) / norm
            out.append(score)
        return out
