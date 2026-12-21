"""Answering: sources in, a cited answer out, then a check of the citations.

The model sees numbered sources. Each source's header says what the
document is, its date, and what it replaces, changes, or is changed by, so
the model can tell the current value from an old one. It is told to answer
only from the sources, to cite them as [n], and to reply NOT_IN_DOCUMENTS
when they don't hold the answer.

The answer is then checked without a model:
  - does it cite anything, and do the cited numbers exist?
  - does every number in the answer appear in a cited source? (a made-up
    torque value is the failure that matters most here)
An answer that fails a check is reported as UNGROUNDED rather than hidden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import observe

ABSTAIN = "NOT_IN_DOCUMENTS"

SYSTEM_PROMPT = """You answer questions from wind farm staff using only the numbered sources that come with each question.

Rules:
1. Use only the sources. If they do not contain the answer, reply with NOT_IN_DOCUMENTS on the first line and then one sentence saying what is missing. Never fill a gap from general knowledge, and never guess a number.
2. Cite every fact with the number of the source it came from in square brackets, like [2]. Cite the source that states the fact, not one that merely mentions the topic.
3. Sources can disagree. Each source header says what the document is, its date, and what it replaces or changes. Give the value from the newest document that applies to the question, and say briefly what it replaced. Text marked "Quoted earlier message" is history, not a decision.
4. Some sources are scans with character errors (gearb0x means gearbox, oi1 means oil). Read through the errors; do not repeat them.
5. Keep numbers and units exactly as the source writes them. Do not convert units.
6. Answer first, in at most four sentences. No preamble."""


@dataclass
class Answer:
    text: str
    outcome: str                         # ANSWERED, NO_ANSWER or UNGROUNDED
    abstained: bool = False
    citations: list = field(default_factory=list)      # source numbers the answer cites, in order
    cited_docs: list = field(default_factory=list)     # their document ids
    problems: list = field(default_factory=list)
    sources: list = field(default_factory=list)        # the hits the model was given
    input_tokens: int = 0
    output_tokens: int = 0


def source_header(index, hit, number: int) -> str:
    doc = index.docs[hit.chunk.doc_id]
    where = doc.id + (f", page {hit.chunk.page}" if hit.chunk.page else "")
    lines = [f"[{number}] {where}" + (f' - "{hit.chunk.section}"' if hit.chunk.section else "")]
    status = [doc.label()]
    for number_replaced in doc.supersedes:
        status.append(f"replaces {number_replaced}")
    for change in doc.amends:
        status.append(f"changes {change['doc_no']}" + (f" section {change['section']}" if change["section"] else ""))
    for change in doc.amended_by:
        by = index.docs[change["by"]]
        part = f"section {change['section']} of this document" if change["section"] else "this document"
        status.append(f"{part} is changed by {by.doc_no or by.title} dated {by.effective}: "
                      f"where they differ, {by.doc_no or by.title} applies")
    if doc.superseded_by:
        newer = index.docs[doc.superseded_by]
        status.append(f"SUPERSEDED by {newer.doc_no or newer.title} - do not use its values")
    lines.append("    (" + "; ".join(status) + ")")
    return "\n".join(lines)


def build_messages(index, question: str, hits: list) -> list:
    blocks = []
    for number, hit in enumerate(hits, 1):
        blocks.append(source_header(index, hit, number) + "\n" + hit.chunk.text)
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_CITE = re.compile(r"\[(\d{1,2})\]")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:[./]\d+)*")


def _plain_number(text: str) -> str:
    return text.replace(",", "").rstrip(".")


def unsupported_numbers(answer: str, grounding: str) -> list:
    """Numbers in the answer that are not in the text it is supposed to rest on."""
    body = _CITE.sub(" ", answer)
    haystack = grounding.replace(",", "")
    missing = []
    for raw in _NUMBER.findall(body):
        number = _plain_number(raw)
        if not number or number in missing:
            continue
        if not re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", haystack):
            missing.append(number)
    return missing


def check(index, question: str, text: str, hits: list) -> Answer:
    """Reads the model's reply and decides how it came out."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    if not text.strip() or ABSTAIN in first_line.upper().replace(" ", "_"):
        return Answer(text.strip() or ABSTAIN, "NO_ANSWER", abstained=True, sources=hits)
    cited = [int(n) for n in _CITE.findall(text)]
    valid = [n for n in dict.fromkeys(cited) if 1 <= n <= len(hits)]
    problems = []
    if not cited:
        problems.append("no citation")
    elif len(valid) < len(set(cited)):
        problems.append("citation to a source that was not given")
    used = [hits[n - 1] for n in valid] or hits
    grounding = question + "\n" + "\n".join(
        source_header(index, h, i) + "\n" + h.chunk.text for i, h in enumerate(used, 1))
    for number in unsupported_numbers(text, grounding):
        problems.append(f"number not in cited sources: {number}")
    return Answer(text.strip(), "UNGROUNDED" if problems else "ANSWERED", citations=valid,
                  cited_docs=list(dict.fromkeys(hits[n - 1].chunk.doc_id for n in valid)),
                  problems=problems, sources=hits)


def answer(index, client, question: str, hits: list) -> Answer:
    if not hits:
        observe.log("info", "nothing retrieved; the model was not called")
        return Answer(f"{ABSTAIN}\nNo passage the user may read matches the question.", "NO_ANSWER", abstained=True)
    response = client.chat(build_messages(index, question, hits), label="answer", shown=question)
    with observe.step("check citations", "other", input=response.text) as step:
        result = check(index, question, response.text, hits)
        step.output = {"outcome": result.outcome, "cited_sources": result.citations,
                       "cited_documents": result.cited_docs, "problems": result.problems or None}
    result.input_tokens, result.output_tokens = response.input_tokens, response.output_tokens
    for problem in result.problems:
        observe.log("warn", problem)
    return result
