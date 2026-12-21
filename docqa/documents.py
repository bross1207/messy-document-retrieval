"""Loading: turns each file into a list of blocks (headings, paragraphs, table rows).

Every format has its own mess, and each loader deals with the kind it gets:

  PDF    page headers and footers repeated on every page; words hyphenated
         across lines; tables that come out as columns of spaced text and
         carry on over a page break without their header; contents pages;
         pages that are pictures with no text at all (reported, not read)
  HTML   navigation, cookie banners, sidebars, scripts and footers around
         the actual page
  email  the reply on top of a quoted thread, signatures and disclaimers
  CSV    blank rows, quoted commas
  Markdown and plain text

A table row is kept together with its column names ("Fastener: Tower flange
bolt; Size: M36; Torque (N·m): 2800"), so a row still makes sense when it
is retrieved on its own, away from its header.

To support another format, write a function that returns a RawDoc and add
it to LOADERS.
"""
from __future__ import annotations

import csv
import email
import email.policy
import hashlib
import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Block:
    kind: str                 # "heading", "text" or "row"
    text: str
    level: int = 0            # headings: 1 = top
    page: int = 0             # PDFs: page number, else 0
    quoted: bool = False      # email: part of an earlier, quoted message
    table: int = 0            # rows of the same table share a number


@dataclass
class RawDoc:
    path: str                 # relative to the corpus folder, with forward slashes
    kind: str
    title: str
    blocks: list = field(default_factory=list)
    pages: int = 0
    meta: dict = field(default_factory=dict)       # found by the loader (email date, HTML last-modified)
    warnings: list = field(default_factory=list)
    page_lines: list = field(default_factory=list)  # PDFs only, until boilerplate is removed

    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    def fingerprint(self) -> str:
        """The same for two files with the same words, whatever they are called."""
        words = re.sub(r"\s+", " ", self.text()).strip().lower()
        return hashlib.sha1(words.encode("utf-8")).hexdigest()


def row_text(header, cells) -> str:
    cells = [c.strip() for c in cells]
    if header and len(header) == len(cells):
        return "; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)
    return " | ".join(c for c in cells if c)


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

_GAP = re.compile(r"\s{3,}")                    # a column gap in layout-preserving text
_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.{1,70})$")
_DIGITS = re.compile(r"\d")


def load_pdf(path: Path, rel: str) -> RawDoc:
    import pypdf  # imported here so the other loaders work without it

    reader = pypdf.PdfReader(str(path))
    doc = RawDoc(rel, "pdf", path.stem, pages=len(reader.pages))
    for number, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception as e:  # a damaged page should not lose the document
            doc.warnings.append(f"page {number}: text could not be read ({type(e).__name__})")
            text = ""
        lines = [line.rstrip() for line in text.splitlines()]
        if not any(line.strip() for line in lines):
            doc.warnings.append(f"page {number}: no text layer (scanned image?) - needs OCR")
        doc.page_lines.append(lines)
    return doc


def _edge_lines(lines, count: int = 2):
    """The first and last non-empty lines of a page: where headers and footers live."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return set(filled[:count] + filled[-count:])


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip()))


def remove_boilerplate(docs: list) -> int:
    """Drops page headers and footers from PDFs. A line at the top or bottom
    of a page counts as boilerplate when the same line (page numbers aside)
    is on most pages of its document, or appears in three or more documents.
    Returns how many lines were removed."""
    across = {}
    for doc in docs:
        shapes = {_shape(lines[i]) for lines in doc.page_lines for i in _edge_lines(lines)}
        for shape in shapes:
            across[shape] = across.get(shape, 0) + 1
    removed = 0
    for doc in docs:
        within = {}
        for lines in doc.page_lines:
            for shape in {_shape(lines[i]) for i in _edge_lines(lines)}:
                within[shape] = within.get(shape, 0) + 1
        pages = len(doc.page_lines)
        for lines in doc.page_lines:
            for i in sorted(_edge_lines(lines), reverse=True):
                shape = _shape(lines[i])
                repeated_here = pages >= 2 and within[shape] >= max(2, round(pages * 0.6))
                if repeated_here or across.get(shape, 0) >= 3:
                    del lines[i]
                    removed += 1
    return removed


def _dehyphenate(lines: list) -> list:
    """Joins "main-" / "tenance" back into one word."""
    out = []
    for line in lines:
        prev = out[-1] if out else ""
        if prev and re.search(r"[a-z]-$", prev.rstrip()) and re.match(r"\s*[a-z]", line):
            first, _, rest = line.strip().partition(" ")
            out[-1] = prev.rstrip()[:-1] + first
            if rest:
                out.append(rest)
        else:
            out.append(line)
    return out


def pdf_blocks(doc: RawDoc) -> None:
    """Turns the cleaned page lines into blocks. Call after remove_boilerplate."""
    blocks, table_no = [], 0
    last_header, last_cols, ended_in_table = None, 0, False
    for page_no, raw in enumerate(doc.page_lines, 1):
        lines = _dehyphenate(raw)
        # Group the page into runs: ("row", [cells...]) or ("line", text) or ("gap",)
        items = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                items.append(("gap", None))
            elif "...." in stripped:
                continue                                   # contents-page dot leaders
            else:
                cells = _GAP.split(stripped)
                items.append(("row", cells) if len(cells) >= 2 else ("line", stripped))
        i, first_content, page_ended_in_table = 0, True, False
        while i < len(items):
            kind, value = items[i]
            if kind == "gap":
                i += 1
                continue
            if kind == "row":
                rows, j = [value], i + 1
                while j < len(items) and (items[j][0] == "gap" or
                                          (items[j][0] == "row" and len(items[j][1]) == len(value))):
                    if items[j][0] == "row":
                        rows.append(items[j][1])
                    j += 1
                header = None
                if len(rows) >= 2 and not any(_DIGITS.search(c) for c in rows[0]):
                    header, rows = rows[0], rows[1:]
                    table_no += 1
                elif first_content and ended_in_table and last_cols == len(value):
                    header = last_header                   # a table carried over from the previous page
                else:
                    table_no += 1
                for cells in rows:
                    blocks.append(Block("row", row_text(header, cells), page=page_no, table=table_no))
                last_header, last_cols = header, len(value)
                page_ended_in_table = True
                i = j
            else:
                match = _HEADING.match(value)
                if match and not value.endswith((".", ",", ";", ":")) and len(value.split()) <= 9:
                    level = match.group(1).count(".") + 1
                    blocks.append(Block("heading", value, level=level, page=page_no))
                    i += 1
                else:
                    parts, j = [value], i + 1
                    while j < len(items) and items[j][0] == "line" and not _HEADING.match(items[j][1]):
                        parts.append(items[j][1])
                        j += 1
                    blocks.append(Block("text", " ".join(parts), page=page_no))
                    i = j
                page_ended_in_table = False
            first_content = False
        if any(k != "gap" for k, _ in items):
            ended_in_table = page_ended_in_table
    doc.blocks = blocks
    doc.page_lines = []


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

_SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "form", "button", "noscript", "svg"}
_SKIP_NAMES = re.compile(r"nav|menu|sidebar|footer|cookie|banner|breadcrumb|advert", re.I)
_VOID = {"meta", "br", "hr", "img", "link", "input", "source", "wbr", "area", "base", "col", "embed", "track"}
_BLOCK_TAGS = {"p", "li", "div", "section", "article", "main", "td", "th", "tr", "table", "ul", "ol",
               "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "dd", "dt"}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.meta, self.title = [], {}, ""
        self._buf, self._skip_tag, self._skip_depth = [], None, 0
        self._in_title, self._row, self._header, self._table = False, None, None, 0

    def _flush(self, kind="text", level=0):
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if text:
            self.blocks.append(Block(kind, text, level=level))
        return text

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self._skip_tag:
            if tag == self._skip_tag:
                self._skip_depth += 1
            return
        if tag == "meta":
            name = (attrs.get("name") or "").lower()
            if name in ("last-modified", "date", "dcterms.modified") and attrs.get("content"):
                self.meta["date"] = attrs["content"][:10]
            return
        if tag in _VOID:
            if tag == "br":
                self._buf.append(" ")
            return
        label = f'{attrs.get("id") or ""} {attrs.get("class") or ""}'
        if tag in _SKIP_TAGS or _SKIP_NAMES.search(label):
            self._skip_tag, self._skip_depth = tag, 1
            return
        if tag == "title":
            self._in_title = True
        elif tag == "table":
            self._flush()
            self._table += 1
            self._header = None
        elif tag == "tr":
            self._flush()
            self._row = {"cells": [], "head": False}
        elif tag in ("td", "th"):
            self._buf = []
            if self._row is not None and tag == "th":
                self._row["head"] = True
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if self._skip_tag:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skip_tag = None
            return
        if tag == "title":
            self.title = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._buf, self._in_title = [], False
        elif tag in ("td", "th") and self._row is not None:
            self._row["cells"].append(re.sub(r"\s+", " ", "".join(self._buf)).strip())
            self._buf = []
        elif tag == "tr" and self._row is not None:
            row, self._row = self._row, None
            if row["head"] and self._header is None:
                self._header = row["cells"]
            elif any(row["cells"]):
                self.blocks.append(Block("row", row_text(self._header, row["cells"]), table=self._table))
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush("heading", int(tag[1]))
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if not self._skip_tag:
            self._buf.append(data)


def load_html(path: Path, rel: str) -> RawDoc:
    page = _Page()
    page.feed(path.read_text(encoding="utf-8", errors="replace"))
    page.close()
    page._flush()
    title = next((b.text for b in page.blocks if b.kind == "heading"), "") or page.title or path.stem
    return RawDoc(rel, "html", title, page.blocks, meta=page.meta)


# --------------------------------------------------------------------------
# Email
# --------------------------------------------------------------------------

_HISTORY = re.compile(r"^(-{2,}\s*Original Message\s*-{2,}|On .{5,80} wrote:|_{10,}|From: .+\n?Sent: .+)$", re.I)
_DISCLAIMER = re.compile(r"^this (e-?mail|message)\b.{0,60}\b(confidential|intended (solely|only))", re.I)


def _paragraphs(text: str) -> list:
    return [re.sub(r"[ \t]*\n[ \t]*", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def load_email(path: Path, rel: str) -> RawDoc:
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    part = msg.get_body(preferencelist=("plain", "html"))
    body = part.get_content() if part is not None else ""
    lines = body.replace("\r\n", "\n").split("\n")
    cut = next((i for i, line in enumerate(lines) if line.startswith(">") or _HISTORY.match(line.strip())), len(lines))
    latest = "\n".join(line for line in lines[:cut] if not _DISCLAIMER.match(line.strip()))
    history = "\n".join(re.sub(r"^(>\s?)+", "", line) for line in lines[cut:])
    subject = str(msg.get("Subject") or path.stem)
    doc = RawDoc(rel, "email", subject)
    doc.blocks.append(Block("heading", subject, level=1))
    who = "; ".join(f"{k}: {msg[k]}" for k in ("From", "To", "Date") if msg.get(k))
    doc.blocks.append(Block("text", who))
    doc.blocks += [Block("text", p) for p in _paragraphs(latest)]
    quoted = [p for p in _paragraphs(history) if not _DISCLAIMER.match(p)]
    if quoted:
        doc.blocks.append(Block("heading", "Earlier messages quoted in this email", level=2, quoted=True))
        doc.blocks += [Block("text", p, quoted=True) for p in quoted]
    try:
        doc.meta["date"] = msg["Date"].datetime.date().isoformat()
    except (AttributeError, TypeError, ValueError):
        pass
    return doc


# --------------------------------------------------------------------------
# CSV, Markdown, plain text
# --------------------------------------------------------------------------

def load_csv(path: Path, rel: str) -> RawDoc:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    doc = RawDoc(rel, "csv", path.stem)
    if rows:
        header = [h.strip().replace("_", " ") for h in rows[0]]
        doc.blocks = [Block("row", row_text(header, r), table=1) for r in rows[1:]]
    return doc


def _plain(markdown: str) -> str:
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", markdown)
    text = re.sub(r"(?<![\w*])[*_](?!\s)(.+?)(?<!\s)[*_](?![\w*])", r"\1", text)
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).strip()


def load_markdown(path: Path, rel: str) -> RawDoc:
    doc = RawDoc(rel, "markdown", path.stem)
    para, header, table = [], None, 0

    def flush():
        if para:
            doc.blocks.append(Block("text", "\n".join(para)))
            para.clear()

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush()
            header = None
            doc.blocks.append(Block("heading", _plain(heading.group(2)), level=len(heading.group(1))))
        elif stripped.startswith("|"):
            flush()
            cells = [_plain(c) for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells):
                continue
            if header is None:
                header, table = cells, table + 1
            else:
                doc.blocks.append(Block("row", row_text(header, cells), table=table))
        elif not stripped:
            flush()
            header = None
        else:
            header = None
            para.append(_plain(re.sub(r"^([-*+]|\d+\.)\s+", "- ", stripped)))
    flush()
    first = next((b.text for b in doc.blocks if b.kind == "heading"), "")
    doc.title = first or path.stem
    return doc


def load_text(path: Path, rel: str) -> RawDoc:
    text = path.read_text(encoding="utf-8", errors="replace")
    kept = [line.rstrip() for line in text.splitlines() if not re.fullmatch(r"\s*[=\-_*~]{4,}\s*", line)]
    doc = RawDoc(rel, "text", path.stem)
    for para in re.split(r"\n\s*\n", "\n".join(kept)):
        if para.strip():
            doc.blocks.append(Block("text", "\n".join(line.strip() for line in para.strip().splitlines())))
    return doc


LOADERS = {".pdf": load_pdf, ".html": load_html, ".htm": load_html, ".eml": load_email,
           ".csv": load_csv, ".md": load_markdown, ".txt": load_text}


def load(path: Path, corpus: Path) -> RawDoc:
    rel = path.relative_to(corpus).as_posix()
    return LOADERS[path.suffix.lower()](path, rel)


# --------------------------------------------------------------------------
# What a document says about itself
# --------------------------------------------------------------------------

_DATE = r"(\d{4}-\d{2}-\d{2})"
_NUMBER = r"([A-Z0-9][A-Z0-9]*(?:-[A-Z0-9]+)+)"
_FIELDS = {
    "doc_no": [rf"(?:Document|Bulletin|Report)\s+No:\s*{_NUMBER}", rf"\bRunbook\s+{_NUMBER}"],
    "revision": [r"\bRevision:\s*([A-Z0-9]{1,4})\b"],
    "effective": [rf"\bEffective:\s*{_DATE}", rf"\bDate of inspection:\s*{_DATE}",
                  rf"\bLast updated:\s*{_DATE}", rf"\bReviewed\s+{_DATE}"],
}


def describe(doc: RawDoc) -> dict:
    """Reads the document control details from the top of the text: its
    number, revision, date, and which documents it replaces or changes.
    These decide which of two conflicting documents is the current one."""
    head = "\n".join(b.text for b in doc.blocks[:40])
    out = {"doc_no": "", "revision": "", "effective": doc.meta.get("date", ""), "supersedes": [], "amends": []}
    for name, patterns in _FIELDS.items():
        for pattern in patterns:
            match = re.search(pattern, head)
            if match:
                out[name] = match.group(1)
                break
    match = re.search(rf"\bSupersedes:\s*({_NUMBER[1:-1]}(?:\s*,\s*{_NUMBER[1:-1]})*)", head)
    if match:
        out["supersedes"] = [s.strip() for s in match.group(1).split(",")]
    for match in re.finditer(rf"\bAmends:\s*{_NUMBER}(?:\s+section\s+(\d+(?:\.\d+)*))?", head):
        out["amends"].append({"doc_no": match.group(1), "section": match.group(2) or ""})
    return out
