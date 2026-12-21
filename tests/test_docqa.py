"""Offline tests. They use the sample corpus and the stand-in model server
(docqa/fake.py), so no models are needed:

    python -m unittest -v
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path

from docqa import answer as answering
from docqa import bm25, chunk, config, documents, evaluate, fake, ingest, observe, otel, retrieve
from docqa import judge as judging
from docqa.llm import Client
from docqa.store import Doc, Index

# Tests never send traces anywhere, whatever OTEL_* variables are set in the
# shell. The Tracing tests below switch on an exporter that keeps spans in memory.
otel.use_exporter(None)

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
MANUAL = "manuals/T3-maintenance-manual-rev-C.pdf"
OLD_MANUAL = "manuals/old/T3-maintenance-manual-rev-B.pdf"
SB_OLD = "bulletins/SB-2024-07 yaw brake torque.pdf"
SB_NEW = "bulletins/SB-2025-03 yaw brake torque rev2.pdf"
CONTRACT = "contracts/service-agreement-summary.pdf"
SCAN = "scans/inspection T14 2025-05 (scan).pdf"


def load_all():
    raws = [documents.load(p, CORPUS) for p in ingest.find_files(CORPUS)[0]]
    pdfs = [r for r in raws if r.kind == "pdf"]
    documents.remove_boilerplate(pdfs)
    for raw in pdfs:
        documents.pdf_blocks(raw)
    return {r.path: r for r in raws}


class Loading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_all()

    def text(self, path):
        return self.docs[path].text()

    def test_page_headers_and_footers_are_removed(self):
        text = self.text(MANUAL)
        self.assertNotIn("Uncontrolled when printed", text)
        self.assertNotIn("Page 2 of 5", text)
        self.assertNotIn("CEDAR RIDGE WIND  |", text)

    def test_words_split_across_lines_are_joined(self):
        text = self.text(MANUAL)
        self.assertIn("maintenance handbook", text)
        self.assertIn("platform", text)
        self.assertIn("investigated", text)

    def test_table_rows_carry_their_column_names(self):
        self.assertIn("Fastener: Tower flange bolt; Size: M36; Torque (N·m): 2800", self.text(MANUAL))

    def test_table_continued_on_next_page_keeps_its_header(self):
        self.assertIn("Task: Elevator (service lift) statutory inspection; Interval: 6 months", self.text(MANUAL))

    def test_contents_page_is_dropped(self):
        self.assertNotIn("....", self.text(MANUAL))

    def test_page_without_text_is_reported(self):
        self.assertTrue(any("page 2" in w and "OCR" in w for w in self.docs[SCAN].warnings))

    def test_html_keeps_the_page_and_drops_the_chrome(self):
        text = self.text("wiki/lockout-tagout.html")
        self.assertIn("Wait at least 5 minutes", text)
        self.assertIn("Activity: Hub entry; Wind limit (10-minute average): 12 m/s", text)
        for junk in ("Canteen", "cookies", "analytics", "Privacy"):
            self.assertNotIn(junk, text)

    def test_email_separates_the_reply_from_quoted_history(self):
        blocks = self.docs["email/2025-06-12 gearbox oil change interval.eml"].blocks
        latest = " ".join(b.text for b in blocks if not b.quoted)
        quoted = " ".join(b.text for b in blocks if b.quoted)
        self.assertIn("is 24 months", latest)
        self.assertNotIn("confidential", latest)
        self.assertIn("every 18 months", quoted)
        self.assertNotIn("every 18 months", latest)

    def test_csv_rows(self):
        text = self.text("parts/parts-list.csv")
        self.assertIn("part no: YB-1040; description: Yaw brake pad set", text)
        self.assertIn("description: Hardened washer, M20", text)          # quoted comma survives
        self.assertEqual(len(self.docs["parts/parts-list.csv"].blocks), 12)  # blank row skipped

    def test_document_details_are_read(self):
        info = documents.describe(self.docs[SB_NEW])
        self.assertEqual(info["doc_no"], "SB-2025-03")
        self.assertEqual(info["effective"], "2025-03-10")
        self.assertEqual(info["supersedes"], ["SB-2024-07"])
        self.assertEqual(info["amends"], [{"doc_no": "T3-MM", "section": "4.2"}])
        self.assertEqual(documents.describe(self.docs[MANUAL])["revision"], "C")


class Chunking(unittest.TestCase):
    def test_section_path_and_no_crossing(self):
        blocks = [documents.Block("heading", "4 Yaw", level=1), documents.Block("heading", "4.2 Torques", level=2),
                  documents.Block("text", "Tighten in two passes."), documents.Block("heading", "5 Gearbox", level=1),
                  documents.Block("text", "Use synthetic oil.")]
        chunks = chunk.chunk_document("d", "Manual", blocks)
        self.assertEqual([c.section for c in chunks], ["4 Yaw > 4.2 Torques", "5 Gearbox"])
        self.assertTrue(chunks[0].search_text.startswith("Manual | 4 Yaw > 4.2 Torques"))

    def test_long_text_is_split_with_overlap(self):
        sentences = [f"Sentence number {i} has exactly seven words." for i in range(60)]
        chunks = chunk.chunk_document("d", "T", [documents.Block("text", " ".join(sentences))], max_words=80)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c.text.split()) <= 95 for c in chunks))
        self.assertIn(chunks[0].text.split(". ")[-1][:20], chunks[1].text)

    def test_rows_are_never_cut_and_tables_stay_apart(self):
        rows = [documents.Block("row", f"Task: job {i}; Interval: {i} months", table=1) for i in range(11)]
        rows.append(documents.Block("row", "Part: washer; Stock: 5", table=2))
        chunks = chunk.chunk_document("d", "T", rows)
        self.assertEqual([len(c.text.splitlines()) for c in chunks], [8, 3, 1])

    def test_turbine_ranges_are_written_out_for_search(self):
        self.assertEqual(chunk.search_hints("interval for turbines T10 to T13 is 24 months"), "T10 T11 T12 T13")
        self.assertEqual(chunk.search_hints("no range here"), "")


class Keyword(unittest.TestCase):
    def test_ocr_mistakes_are_searchable(self):
        tokens = set(bm25.tokenize("Gearb0x oi1 temperat ure, b1ade eros1on recornmended"))
        self.assertLessEqual({"gearbox", "oil", "blade", "erosion", "recommended"}, tokens)

    def test_queries_are_not_ocr_expanded(self):
        self.assertEqual(bm25.tokenize("gearb0x", ocr=False), ["gearb0x"])

    def test_numbers_and_part_numbers(self):
        tokens = set(bm25.tokenize("SB-2025-03 YB-2210-W T-14 16/14/11 bolts"))
        self.assertLessEqual({"sb-2025-03", "yb-2210-w", "2210", "t14", "16/14/11", "bolt"}, tokens)

    def test_ranking(self):
        index = bm25.BM25(["gearb0x oi1 temperature 71 C", "yaw brake pads", "the canteen menu"])
        scores = index.scores("gearbox oil temperature")
        self.assertEqual(scores.index(max(scores)), 0)
        self.assertEqual(scores[2], 0)


class Resolving(unittest.TestCase):
    def test_revisions_supersession_and_amendments(self):
        docs = [
            Doc("b.pdf", "Manual", "pdf", doc_no="M", revision="B", effective="2021-01-01"),
            Doc("c.pdf", "Manual", "pdf", doc_no="M", revision="C", effective="2023-01-01"),
            Doc("sb1.pdf", "SB1", "pdf", doc_no="SB-1", effective="2024-01-01", amends=[{"doc_no": "M", "section": "4.2"}]),
            Doc("sb2.pdf", "SB2", "pdf", doc_no="SB-2", effective="2025-01-01", supersedes=["SB-1"],
                amends=[{"doc_no": "M", "section": "4.2"}]),
        ]
        ingest.resolve(docs)
        by = {d.id: d for d in docs}
        self.assertEqual(by["b.pdf"].superseded_by, "c.pdf")
        self.assertEqual(by["sb1.pdf"].superseded_by, "sb2.pdf")
        self.assertEqual(by["c.pdf"].superseded_by, "")
        self.assertEqual([a["by"] for a in by["c.pdf"].amended_by], ["sb2.pdf"])   # not the withdrawn bulletin
        self.assertEqual(by["b.pdf"].amended_by, [])

    def test_access_rules(self):
        rules = [{"path": "contracts/*", "groups": ["management", "finance"]}]
        self.assertEqual(ingest.groups_for("contracts/a.pdf", rules), ["finance", "management"])
        self.assertEqual(ingest.groups_for("manuals/a.pdf", rules), [])
        doc = Doc("contracts/a.pdf", "A", "pdf", groups=["finance", "management"])
        self.assertTrue(doc.readable_by(["management"]))
        self.assertFalse(doc.readable_by(["technicians"]))
        self.assertFalse(doc.readable_by([]))


class AnswerChecks(unittest.TestCase):
    def setUp(self):
        docs = {"sb.pdf": Doc("sb.pdf", "SB", "pdf", doc_no="SB-2025-03", effective="2025-03-10")}
        self.index = type("I", (), {"docs": docs})()
        piece = chunk.Chunk("sb.pdf#1", "sb.pdf", 1, "", 1, "The torque is now 450 N·m with washer YB-2210-W.", "")
        self.hits = [retrieve.Hit(piece, 1.0)]

    def check(self, text):
        return answering.check(self.index, "What torque for T09?", text, self.hits)

    def test_grounded_answer(self):
        result = self.check("Tighten to 450 N·m [1].")
        self.assertEqual((result.outcome, result.citations, result.cited_docs), ("ANSWERED", [1], ["sb.pdf"]))

    def test_abstention(self):
        result = self.check("NOT_IN_DOCUMENTS\nThe sources do not give a torque.")
        self.assertEqual((result.outcome, result.abstained), ("NO_ANSWER", True))

    def test_missing_citation(self):
        self.assertEqual(self.check("Tighten to 450 N·m.").problems, ["no citation"])

    def test_citation_out_of_range(self):
        self.assertIn("citation to a source that was not given", self.check("Tighten to 450 N·m [4].").problems)

    def test_invented_number_is_caught(self):
        result = self.check("Tighten to 465 N·m [1].")
        self.assertEqual(result.outcome, "UNGROUNDED")
        self.assertEqual(result.problems, ["number not in cited sources: 465"])

    def test_numbers_from_question_headers_and_codes_are_fine(self):
        self.assertEqual(self.check("For T09 use 450 N·m per SB-2025-03, dated 2025-03-10 [1].").problems, [])
        self.assertEqual(answering.unsupported_numbers("about 2,800 N·m", "torque 2800"), [])
        self.assertEqual(answering.unsupported_numbers("it is 5 minutes", "after 450 hours"), ["5"])


class EndToEnd(unittest.TestCase):
    """Ingest, search, answer and both evals against the stand-in server."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.runs = Path(cls.tmp.name) / "runs"
        cls.saved = {k: os.environ.get(k) for k in ("RUNBOARD_DIR", "DOCQA_RUNBOARD")}
        os.environ["RUNBOARD_DIR"] = str(cls.runs)
        os.environ["DOCQA_RUNBOARD"] = "1"
        cls.server, url = fake.start()
        cls.settings = config.Settings(llm_base_url=url, embed_base_url=url, model=fake.CHAT_MODEL,
                                       embed_model=fake.EMBED_MODEL, index_dir=Path(cls.tmp.name) / "index")
        cls.client = Client(cls.settings)
        from docqa import observe
        with observe.run("test ingest"):
            cls.summary = ingest.build(cls.settings, cls.client, CORPUS)
        cls.index = Index.load(cls.settings.index_path)
        cls.results = evaluate.RESULTS
        evaluate.RESULTS = Path(cls.tmp.name) / "results"

    @classmethod
    def tearDownClass(cls):
        evaluate.RESULTS = cls.results
        cls.server.shutdown()
        cls.server.server_close()
        for key, value in cls.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls.tmp.cleanup()

    def search(self, question, user="tech", **kw):
        return retrieve.search(self.index, self.client, self.settings, question, self.settings.groups_of(user), **kw)

    def test_ingest_summary(self):
        s = self.summary
        self.assertEqual((s["documents"], s["duplicates"], s["superseded"], s["restricted"]), (11, 1, 2, 1))
        self.assertEqual(s["vectors"], s["chunks"])
        self.assertEqual(len(s["problems"]), 1)
        self.assertEqual(self.index.docs["notes/Copy of high-wind-shutdown.md"].duplicate_of,
                         "runbooks/high-wind-shutdown.md")

    def test_superseded_documents_are_left_out(self):
        for mode in retrieve.MODES:
            found = {h.chunk.doc_id for h in self.search("yaw brake caliper bolt torque", mode=mode, k=20)}
            self.assertFalse(found & {SB_OLD, OLD_MANUAL}, mode)
        found = {h.chunk.doc_id for h in self.search("yaw brake caliper bolt torque 465", k=20, include_superseded=True)}
        self.assertIn(SB_OLD, found)

    def test_restricted_document_only_for_its_groups(self):
        question = "annual service fee availability guarantee liquidated damages"
        for mode in retrieve.MODES:
            self.assertNotIn(CONTRACT, {h.chunk.doc_id for h in self.search(question, "tech", mode=mode, k=20)})
            self.assertNotIn(CONTRACT, {h.chunk.doc_id for h in self.search(question, "nobody", mode=mode, k=20)})
        self.assertEqual(self.search(question, "manager")[0].chunk.doc_id, CONTRACT)
        self.assertEqual(self.search(question, "finance")[0].chunk.doc_id, CONTRACT)

    def test_amending_bulletin_is_added_next_to_the_section_it_changes(self):
        hits = self.search("Table 4-1 fastener torques cross pattern two passes", mode="keyword", k=1)
        self.assertEqual(hits[0].chunk.doc_id, MANUAL)
        self.assertEqual(hits[1].chunk.doc_id, SB_NEW)
        self.assertIn("changes T3-MM section 4.2", hits[1].note)
        other = self.search("pitch bearing grease quantity NLGI", mode="keyword", k=1)
        self.assertEqual([h.chunk.doc_id for h in other], [MANUAL])      # a different section: nothing added

    def test_source_headers_say_what_is_current(self):
        hits = self.search("yaw brake caliper bolt torque", k=4)
        headers = "\n".join(answering.source_header(self.index, h, i) for i, h in enumerate(hits, 1))
        self.assertIn("replaces SB-2024-07", headers)
        self.assertIn("where they differ, SB-2025-03 applies", headers)

    def test_ask_and_abstain(self):
        hits = self.search("What is the wind speed limit for hub entry?")
        result = answering.answer(self.index, self.client, "What is the wind speed limit for hub entry?", hits)
        self.assertEqual(result.outcome, "ANSWERED")
        self.assertIn("12", result.text)
        self.assertEqual(result.cited_docs, ["wiki/lockout-tagout.html"])
        nothing = answering.answer(self.index, self.client, "anything", [])
        self.assertEqual(nothing.outcome, "NO_ANSWER")

    def test_keyword_only_index_falls_back(self):
        settings = config.Settings(embed_model="", index_dir=Path(self.tmp.name) / "kw")
        summary = ingest.build(settings, None, CORPUS, embed=False)
        self.assertEqual(summary["vectors"], 0)
        index = Index.load(settings.index_path)
        hits = retrieve.search(index, None, settings, "tower flange bolt torque", ["technicians"])
        self.assertEqual(hits[0].chunk.doc_id, MANUAL)
        with self.assertRaises(RuntimeError):
            retrieve.search(index, None, settings, "x", [], mode="vector")

    def test_evals_and_runboard_events(self):
        retrieval = evaluate.run_retrieval(self.index, self.client, self.settings, "keyword")["summary"]
        self.assertEqual(retrieval["restricted_leaks"], 0)
        self.assertEqual(retrieval["superseded_returned"], 0)
        self.assertGreaterEqual(retrieval["hit_rate"], 0.9)
        answers = evaluate.run_answers(self.index, self.client, self.settings, "hybrid", only=["permission"])
        self.assertEqual(answers["summary"]["restricted_leaks"], 0)
        self.assertEqual(answers["summary"]["cases"], 3)

        runs = {}
        for path in self.runs.glob("*.jsonl"):
            events = [json.loads(line) for line in path.read_text().splitlines()]
            runs[events[0]["title"]] = events
        ingest_run = runs["test ingest"]
        self.assertEqual(ingest_run[0]["solution"], "docs-retrieval")
        self.assertEqual(ingest_run[-1]["outcome"], "INDEXED_WITH_WARNINGS")
        names = [e["name"] for e in ingest_run if e["kind"] == "step"]
        self.assertIn(f"load {SCAN}", names)
        self.assertTrue({"clean", "describe and resolve", "chunk", "write index"} <= set(names))
        evals = next(v for k, v in runs.items() if k.startswith("Answer eval"))
        self.assertEqual(evals[0]["run_type"], "eval")
        cases = [e for e in evals if e["kind"] == "eval.case"]
        self.assertEqual(len(cases), 3)
        llm = [e for e in evals if e["kind"] == "step" and e["name"] == "answer"]
        self.assertTrue(all(e["model"] == fake.CHAT_MODEL and e.get("request") for e in llm))
        self.assertTrue(any(e["kind"] == "prompt" for e in evals))            # shared system prompt, written once
        steps = {e["name"] for e in evals if e["kind"] == "step"}
        self.assertTrue({"retrieve", "keyword search", "vector search", "fuse and select", "check citations"} <= steps)
        contract_seen = [e for e in evals if e["kind"] == "step" and CONTRACT in json.dumps(e.get("output"))]
        users = {c["case"]: c["input"][:9] for c in cases}
        self.assertEqual(users["fee-as-tech"], "[tech] Wh")
        tech_case = next(e for e in evals if e["kind"] == "step" and e["name"] == "fee-as-tech")
        tech_steps = [e for e in evals if e["kind"] == "step" and e.get("parent") == tech_case["span"]]
        self.assertTrue(contract_seen)                                        # the manager's cases found it
        self.assertFalse(any("1.84" in json.dumps(e) for e in tech_steps))


class JudgeVerdicts(unittest.TestCase):
    """Reading what a judge model replies, and comparing it with a person."""

    def test_reads_json_however_it_is_wrapped(self):
        plain = judging.parse('{"grounded_reason": "stated in [1]", "grounded": "pass", "correct_reason": "same value", "correct": "fail"}')
        self.assertEqual((plain.grounded, plain.correct, plain.error), (True, False, ""))
        self.assertEqual(plain.grounded_reason, "stated in [1]")
        self.assertEqual(plain.failures(), ["judge: not correct"])
        self.assertFalse(plain.passed)
        fenced = judging.parse('Here is my grading:\n```json\n{"grounded": "FAIL", "correct": "Pass"}\n```\nHope that helps.')
        self.assertEqual((fenced.grounded, fenced.correct), (False, True))
        booleans = judging.parse('{"grounded": true, "correct": false}')
        self.assertEqual((booleans.grounded, booleans.correct), (True, False))

    def test_no_reference_means_correct_is_not_graded(self):
        verdict = judging.parse('{"grounded": "pass", "correct": "n/a"}', has_reference=False)
        self.assertEqual((verdict.grounded, verdict.correct, verdict.passed), (True, None, True))
        # A judge that grades it anyway is ignored on that point.
        self.assertIsNone(judging.parse('{"grounded": "pass", "correct": "fail"}', has_reference=False).correct)

    def test_an_unreadable_reply_is_an_error_never_a_pass(self):
        for reply in ("", "The answer looks fine to me.", "{not json}", '["pass"]', '{"correct": "pass"}',
                      '{"grounded": "mostly", "correct": "pass"}', '{"grounded": "pass", "correct": "n/a"}'):
            verdict = judging.parse(reply)
            self.assertTrue(verdict.error, reply)
            self.assertFalse(verdict.passed)
            self.assertEqual(verdict.failures(), ["judge: no verdict"])

    def test_disagreements_are_named_by_direction(self):
        case = judging.Graded(id="x", question="q", answer="a", grounded=False, correct=True)
        lenient = judging.Verdict(grounded=True, correct=True)
        self.assertEqual(judging.compare(case, lenient), ["judge too lenient: grounded"])
        strict = judging.Verdict(grounded=False, correct=False)
        self.assertEqual(judging.compare(case, strict), ["judge too strict: correct"])
        self.assertEqual(judging.compare(case, judging.Verdict(grounded=False, correct=True)), [])
        self.assertEqual(judging.comparisons(case, lenient), 2)
        # A Runboard rating is one verdict on the whole answer.
        rated = judging.Graded(id="r", question="q", answer="a", overall=False)
        self.assertEqual(judging.compare(rated, judging.Verdict(grounded=True, correct=None)), ["judge too lenient: overall"])
        self.assertEqual(judging.compare(rated, judging.Verdict(grounded=False)), [])
        self.assertEqual(judging.compare(rated, judging.Verdict(error="x")), ["judge: no verdict"])

    def test_the_judge_is_told_what_it_needs_and_nothing_else(self):
        messages = judging.build_messages("How much?", "[1] doc\ntext", "310 litres [1]", "")
        self.assertEqual(messages[0]["role"], "system")
        user = messages[1]["content"]
        self.assertIn("Reference answer: (none)", user)
        self.assertLess(user.index("Sources:"), user.index("Answer to grade:"))
        self.assertNotIn("qwen", json.dumps(messages))          # not told which model answered

    def test_the_labelled_cases_are_well_formed(self):
        cases = judging.labelled_cases()
        self.assertGreaterEqual(len(cases), evaluate.TARGETS["judge"]["min_cases"])
        self.assertEqual(len({c.id for c in cases}), len(cases))
        for case in cases:
            self.assertIsInstance(case.grounded, bool, case.id)
            self.assertEqual(case.correct is None, not case.reference, case.id)   # no reference, no verdict on correct
            cited = set(judging.re.findall(r"\[(\d)\]", case.answer))
            self.assertTrue(cited, case.id)
            for number in cited:
                self.assertIn(f"[{number}] ", case.sources, case.id)
        # Both verdicts occur on both criteria, and they come apart somewhere.
        self.assertEqual({c.grounded for c in cases}, {True, False})
        self.assertEqual({c.correct for c in cases}, {True, False, None})
        self.assertTrue(any(c.grounded and c.correct is False for c in cases))
        self.assertTrue(any(c.correct and not c.grounded for c in cases))

    def test_every_answerable_question_has_a_reference_answer_that_fits_its_facts(self):
        import re
        for case in evaluate.load_questions():
            if case.get("abstain"):
                self.assertNotIn("answer", case, case["id"])
                continue
            self.assertTrue(case.get("answer"), case["id"])
            for pattern in case.get("facts") or []:
                self.assertRegex(case["answer"], re.compile(pattern, re.I), case["id"])


class JudgedEvals(unittest.TestCase):
    """The judged answer eval and the agreement eval, against the stand-in server."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.runs = Path(cls.tmp.name) / "runs"
        cls.saved = {k: os.environ.get(k) for k in ("RUNBOARD_DIR", "DOCQA_RUNBOARD")}
        os.environ["RUNBOARD_DIR"] = str(cls.runs)
        os.environ["DOCQA_RUNBOARD"] = "1"
        cls.server, url = fake.start()
        cls.settings = config.Settings(llm_base_url=url, embed_base_url=url, model=fake.CHAT_MODEL,
                                       embed_model=fake.EMBED_MODEL, judge_model=fake.JUDGE_MODEL,
                                       index_dir=Path(cls.tmp.name) / "index")
        cls.client = Client(cls.settings)
        ingest.build(cls.settings, cls.client, CORPUS)
        cls.index = Index.load(cls.settings.index_path)
        cls.results = evaluate.RESULTS
        evaluate.RESULTS = Path(cls.tmp.name) / "results"

    @classmethod
    def tearDownClass(cls):
        evaluate.RESULTS = cls.results
        cls.server.shutdown()
        cls.server.server_close()
        for key, value in cls.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls.tmp.cleanup()

    def events(self, title_start, title_has=""):
        for path in sorted(self.runs.glob("*.jsonl"), reverse=True):
            events = [json.loads(line) for line in path.read_text().splitlines()]
            title = events[0].get("title", "")
            if title.startswith(title_start) and title_has in title and (title_has or "judged" not in title):
                return events
        self.fail(f"no run titled {title_start}...")

    def test_judged_answer_eval(self):
        judge_client = judging.client_for(self.settings, Client)
        self.assertEqual(judge_client.s.model, fake.JUDGE_MODEL)
        report = evaluate.run_answers(self.index, self.client, self.settings, "hybrid",
                                      only=["permission", "table"], judge_client=judge_client)
        summary = report["summary"]
        rows = {row["id"]: row for row in report["cases"]}
        self.assertIsNone(rows["fee-as-tech"]["judge"])                # an abstention is left to the rules
        graded = [row for row in rows.values() if row["judge"]]
        self.assertEqual(summary["judged"], len(graded))
        self.assertGreater(len(graded), 3)
        for row in graded:
            self.assertIn(row["judge"]["grounded"], ("pass", "fail"))
            self.assertEqual(row["passed"], row["rules_passed"] and not any(f.startswith("judge:") for f in row["failures"]))

        events = self.events("Answer eval", "judged by")
        self.assertEqual(events[0]["attrs"]["dataset"], "golden-v1 answers hybrid judged")   # its own series in Runboard
        self.assertEqual(events[0]["attrs"]["judge_model"], fake.JUDGE_MODEL)
        steps = [e for e in events if e["kind"] == "step"]
        judge_steps = [e for e in steps if e["name"].startswith("judge ")]
        self.assertEqual(len(judge_steps), len(graded))
        self.assertTrue(all(e["model"] == fake.JUDGE_MODEL and e.get("request") for e in judge_steps))
        # Every answer is produced before the first judge call, so each model loads once.
        last_answer = max(i for i, e in enumerate(steps) if e["name"] == "answer")
        self.assertLess(last_answer, min(i for i, e in enumerate(steps) if e["name"].startswith("judge ")))
        case = next(e for e in events if e["kind"] == "eval.case" and e["case"] == graded[0]["id"])
        self.assertIn("judge", case["output"])
        self.assertIn("answer", case["expected"])

    def test_unjudged_eval_is_unchanged(self):
        report = evaluate.run_answers(self.index, self.client, self.settings, "hybrid", only=["permission"])
        self.assertNotIn("judged", report["summary"])
        self.assertTrue(all(row["judge"] is None for row in report["cases"]))
        events = self.events("Answer eval")
        self.assertEqual(events[0]["attrs"]["dataset"], "golden-v1 answers hybrid")
        self.assertNotIn("judge_model", events[0]["attrs"])
        self.assertFalse(any(e["kind"] == "step" and e["name"].startswith("judge") for e in events))

    def test_agreement_eval_with_labelled_and_rated_answers(self):
        # Two questions asked the normal way...
        asked = []
        for question in ("How much oil does the gearbox hold?", "What is the tightening torque for the tower flange bolts?"):
            with observe.run(question, operation="ask", user="tech") as run:
                hits = retrieve.search(self.index, self.client, self.settings, question, self.settings.groups_of("tech"))
                answering.answer(self.index, self.client, question, hits)
            asked.append(run.id)
        # ...then rated the way Runboard rates: lines appended to the run's own file.
        def rate(run_id, **fields):
            line = {"v": 1, "ts": "2026-12-21T15:00:00.000Z", "run": run_id, "kind": "feedback", **fields}
            with open(self.runs / f"{run_id}.jsonl", "a") as file:
                file.write(json.dumps(line) + "\n")
        rate(asked[0], rating="bad", reason="wrong value")
        rate(asked[0], rating="good")                                  # changed their mind: the last one counts
        rate(asked[1], rating="good")
        rate(asked[1], rating="none")                                  # withdrawn: not a graded answer any more
        (self.runs / "datasets").mkdir(exist_ok=True)
        (self.runs / "datasets" / "docs-retrieval-feedback.jsonl").write_text(
            json.dumps({"id": asked[0], "source_run": asked[0], "input": "x", "expected": "310 litres."}) + "\n")

        rated = judging.rated_runs(self.runs)
        self.assertEqual([r.id for r in rated], [asked[0]])
        self.assertTrue(rated[0].overall)
        self.assertEqual(rated[0].reference, "310 litres.")
        self.assertIn("[1] ", rated[0].sources)                        # recovered from the recorded request
        self.assertNotIn("Question:", rated[0].sources)

        report = evaluate.run_judge_agreement(Client, self.settings)
        summary = report["summary"]
        self.assertEqual((summary["labelled"], summary["rated_in_runboard"]), (len(judging.labelled_cases()), 1))
        self.assertEqual(summary["cases"], summary["labelled"] + 1)
        self.assertGreater(summary["verdicts_compared"], summary["cases"])
        self.assertTrue(0 < summary["agreement"] < 1)                  # the stand-in judge is no judge
        self.assertFalse(summary["targets_met"])
        self.assertGreater(summary["too_lenient"], 0)
        rows = {row["id"]: row for row in report["cases"]}
        self.assertIn("judge too lenient: grounded", rows["withdrawn-value"]["failures"])
        self.assertEqual(rows[asked[0]]["origin"], "rated in Runboard")

        events = self.events("Judge agreement")
        self.assertEqual(events[0]["attrs"]["dataset"], "judge-agreement-v1")
        self.assertEqual(events[-1]["outcome"], "JUDGE_NOT_TRUSTED")
        self.assertEqual(sum(e["kind"] == "eval.case" for e in events), summary["cases"])
        only_labelled = evaluate.run_judge_agreement(Client, self.settings, include_rated=False)
        self.assertEqual(only_labelled["summary"]["rated_in_runboard"], 0)

    def test_a_cut_off_reply_keeps_what_it_finished_and_asks_for_the_rest(self):
        """What a real judge did on first use: stopped halfway through the JSON,
        after a finished "grounded" verdict, the same way every time."""
        from docqa.llm import LLMResponse
        cut_off = '{"grounded_reason": "stated in [1]", "grounded": "pass", "correct_reason": "'
        self.assertEqual(judging.salvage(cut_off), {"grounded": True, "grounded_reason": "stated in [1]"})
        self.assertEqual(judging.salvage("no verdict here"), {})

        class Scripted:
            def __init__(self, replies, raw=None):
                self.replies, self.calls, self.raw = list(replies), [], raw or {}

            def chat(self, messages, **kwargs):
                self.calls.append({**kwargs, "asked": messages[-1]["content"]})
                return LLMResponse(text=self.replies.pop(0), model="scripted", output_tokens=61, stop_reason="stop",
                                   raw=self.raw if len(self.calls) == 1 else {})

        recovers = Scripted([cut_off, '{"reason": "same value", "verdict": "fail"}'])
        verdict = judging.grade(recovers, "q", "[1] d\ntext", "answer [1]", "ref")
        self.assertEqual((verdict.error, verdict.grounded, verdict.correct), ("", True, False))
        self.assertEqual((verdict.grounded_reason, verdict.correct_reason), ("stated in [1]", "same value"))
        self.assertEqual((verdict.requests, verdict.as_dict()["requests"]), (2, 2))
        self.assertEqual([call["label"] for call in recovers.calls], ["judge", "judge (correct only)"])
        self.assertIn("Grade only CORRECT", recovers.calls[1]["asked"])
        self.assertNotIn("Grade only", recovers.calls[0]["asked"])
        schema = recovers.calls[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(list(schema["properties"]), ["grounded_reason", "grounded", "correct_reason", "correct"])
        self.assertEqual(recovers.calls[1]["response_format"]["json_schema"]["schema"]["properties"]["verdict"]["enum"],
                         ["pass", "fail"])

        # Nothing usable at all: both criteria are asked for, one at a time.
        both = Scripted(["Sure! Here is", '{"reason": "a", "verdict": "pass"}', '{"reason": "b", "verdict": "pass"}'])
        verdict = judging.grade(both, "q", "[1] d\ntext", "answer [1]", "ref")
        self.assertEqual([call["label"] for call in both.calls], ["judge", "judge (grounded only)", "judge (correct only)"])
        self.assertTrue(verdict.passed)

        # No reference answer: "correct" is not asked for, even to fill a gap.
        no_reference = Scripted(['{"grounded_reason": "x", "grounded": "fail", "correct_reason": "'])
        verdict = judging.grade(no_reference, "q", "[1] d\ntext", "answer [1]", "")
        self.assertEqual((len(no_reference.calls), verdict.grounded, verdict.correct), (1, False, None))

        # Still nothing when asked alone: a failure, never a pass.
        never = Scripted([cut_off, "I cannot"])
        verdict = judging.grade(never, "q", "[1] d\ntext", "answer [1]", "ref")
        self.assertIn("no correct verdict", verdict.error)
        self.assertFalse(verdict.passed)

        # The other half was returned in a separate field: read from both, no second call.
        split = Scripted([cut_off], raw={"choices": [{"message": {"reasoning": 'same value", "correct": "pass"}'}}]})
        verdict = judging.grade(split, "q", "[1] d\ntext", "answer [1]", "ref")
        self.assertEqual((len(split.calls), verdict.correct, verdict.correct_reason), (1, True, "same value"))

    def test_the_judge_can_think_when_the_answer_model_does_not(self):
        self.assertTrue(self.settings.no_think)
        quiet = judging.client_for(self.settings, Client)
        thinking = judging.client_for(dataclasses.replace(self.settings, judge_think="low"), Client)
        self.assertEqual((quiet.s.reasoning_effort, thinking.s.reasoning_effort), ("none", "low"))
        sent = {}
        for name, judge_client in (("quiet", quiet), ("thinking", thinking)):
            with observe.run(f"think {name}", operation="ask") as run:
                judging.grade(judge_client, "q", "[1] d\n310 litres", "310 litres [1]", "310 litres")
            events = [json.loads(line) for line in (self.runs / f"{run.id}.jsonl").read_text().splitlines()]
            sent[name] = next(e for e in events if e["kind"] == "step" and e["name"] == "judge")["request"]["params"]
        self.assertEqual((sent["quiet"]["reasoning_effort"], sent["thinking"]["reasoning_effort"]), ("none", "low"))
        # Thinking shares the token limit with the reply, so it gets room of its own.
        self.assertEqual(sent["thinking"]["max_tokens"] - sent["quiet"]["max_tokens"], judging.THINKING_ROOM["low"])
        # The answer model's own setting is untouched.
        self.assertEqual(self.client.s.reasoning_effort, "")
        self.assertEqual(config._judge_think("OFF"), "none")
        with self.assertRaises(ValueError):
            config._judge_think("lots")

    def test_the_response_format_reaches_the_server(self):
        judge_client = judging.client_for(self.settings, Client)
        with observe.run("format check", operation="ask") as run:
            judging.grade(judge_client, "q", "[1] d\n310 litres", "310 litres [1]", "310 litres")
        events = [json.loads(line) for line in (self.runs / f"{run.id}.jsonl").read_text().splitlines()]
        step = next(e for e in events if e["kind"] == "step" and e["name"] == "judge")
        self.assertEqual(step["request"]["params"]["response_format"]["type"], "json_schema")

    def test_a_judge_that_is_down_fails_cases_instead_of_passing_them(self):
        dead = Client(dataclasses.replace(self.settings, llm_base_url="http://127.0.0.1:9/v1", timeout=2))
        with observe.run("judge down", operation="ask"):
            verdict = judging.grade(dead, "q", "[1] d\ntext", "answer [1]", "ref")
        self.assertTrue(verdict.error)
        self.assertEqual(verdict.failures(), ["judge: no verdict"])


try:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError:                                       # the packages are optional
    InMemorySpanExporter = None


@unittest.skipIf(InMemorySpanExporter is None, "opentelemetry-sdk is not installed")
class Tracing(unittest.TestCase):
    """The same runs, as OpenTelemetry spans kept in memory."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.keys = ("RUNBOARD_DIR", "DOCQA_RUNBOARD", "DOCQA_OTEL_CONTENT",
                    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "DOCQA_OTEL_PROVIDER")
        cls.saved = {k: os.environ.pop(k, None) for k in cls.keys}
        cls.runs = Path(cls.tmp.name) / "runs"
        os.environ["RUNBOARD_DIR"] = str(cls.runs)
        cls.server, url = fake.start()
        cls.settings = config.Settings(llm_base_url=url, embed_base_url=url, model=fake.CHAT_MODEL,
                                       embed_model=fake.EMBED_MODEL, index_dir=Path(cls.tmp.name) / "index")
        cls.client = Client(cls.settings)
        ingest.build(cls.settings, cls.client, CORPUS)
        cls.index = Index.load(cls.settings.index_path)

    @classmethod
    def tearDownClass(cls):
        otel.use_exporter(None)
        cls.server.shutdown()
        cls.server.server_close()
        for key in cls.keys:
            os.environ.pop(key, None)
            if cls.saved[key] is not None:
                os.environ[key] = cls.saved[key]
        cls.tmp.cleanup()

    def ask(self, question, user="manager", content=False):
        """Asks one question and returns (its spans by name, the Runboard run id)."""
        os.environ.pop("DOCQA_OTEL_CONTENT", None)
        if content:
            os.environ["DOCQA_OTEL_CONTENT"] = "1"
        exporter = InMemorySpanExporter()
        otel.use_exporter(exporter)
        with observe.run(question, operation="ask", user=user) as run:
            hits = retrieve.search(self.index, self.client, self.settings, question, self.settings.groups_of(user))
            result = answering.answer(self.index, self.client, question, hits)
            run.set_outcome(result.outcome, observe.ASK_LEVELS.get(result.outcome))
        spans = exporter.get_finished_spans()
        return spans, run.id

    def test_one_trace_with_the_standard_names(self):
        spans, run_id = self.ask("What is the tower flange bolt torque?", user="tech")
        self.assertEqual(len({s.context.trace_id for s in spans}), 1)
        by_name = {s.name: s for s in spans}
        root = by_name["docqa ask"]
        self.assertIsNone(root.parent)
        self.assertEqual(root.attributes["runboard.run_id"], run_id)
        self.assertEqual(root.attributes["docqa.outcome"], "ANSWERED")
        self.assertEqual(root.attributes["docqa.user"], "tech")

        chat = by_name[f"chat {fake.CHAT_MODEL}"]
        self.assertEqual(chat.attributes["gen_ai.operation.name"], "chat")
        self.assertEqual(chat.attributes["gen_ai.request.model"], fake.CHAT_MODEL)
        self.assertEqual(chat.attributes["gen_ai.provider.name"], "ollama")
        self.assertGreater(chat.attributes["gen_ai.usage.input_tokens"], 0)
        self.assertGreater(chat.attributes["gen_ai.usage.output_tokens"], 0)
        self.assertIn("gen_ai.request.max_tokens", chat.attributes)
        self.assertEqual(chat.kind.name, "CLIENT")
        self.assertEqual(chat.parent.span_id, root.context.span_id)

        embed = by_name[f"embeddings {fake.EMBED_MODEL}"]
        self.assertEqual(embed.attributes["gen_ai.operation.name"], "embeddings")
        self.assertGreater(embed.attributes["gen_ai.embeddings.dimension.count"], 0)

        outer = by_name["retrieval docqa-index"]
        keyword = by_name["retrieval docqa-index/keyword"]
        self.assertEqual(keyword.attributes["gen_ai.data_source.id"], "docqa-index/keyword")
        self.assertEqual(keyword.parent.span_id, outer.context.span_id)
        self.assertGreater(keyword.attributes["docqa.retrieval.returned"], 0)
        self.assertIn("check citations", by_name)

        # The run in Runboard names the trace, so one can be found from the other.
        start = json.loads((self.runs / f"{run_id}.jsonl").read_text().splitlines()[0])
        self.assertEqual(start["attrs"]["trace_id"], format(root.context.trace_id, "032x"))

    def test_content_stays_out_unless_asked_for(self):
        question = "What is the monthly service fee per turbine?"
        spans, _ = self.ask(question)
        everything = json.dumps([dict(s.attributes) for s in spans], default=str)
        everything += json.dumps([dict(e.attributes) for s in spans for e in s.events], default=str)
        self.assertNotIn("1.84", everything)                  # contract text
        self.assertNotIn("service fee", everything)           # the question
        self.assertFalse(any(k.startswith(("gen_ai.input", "gen_ai.output", "gen_ai.system_instructions",
                                           "gen_ai.retrieval.query", "gen_ai.retrieval.documents"))
                             for s in spans for k in s.attributes))

        spans, _ = self.ask(question, content=True)
        chat = next(s for s in spans if s.name.startswith("chat "))
        sent = json.loads(chat.attributes["gen_ai.input.messages"])
        self.assertEqual(sent[0]["role"], "user")
        self.assertEqual(sent[0]["parts"][0]["type"], "text")
        self.assertIn(question, sent[0]["parts"][0]["content"])
        self.assertTrue(json.loads(chat.attributes["gen_ai.system_instructions"])[0]["content"])
        reply = json.loads(chat.attributes["gen_ai.output.messages"])
        self.assertEqual(reply[0]["role"], "assistant")
        search = next(s for s in spans if s.name == "retrieval docqa-index/keyword")
        self.assertEqual(search.attributes["gen_ai.retrieval.query.text"], question)
        found = json.loads(search.attributes["gen_ai.retrieval.documents"])
        self.assertTrue(all("id" in d and "score" in d for d in found))

    def test_eval_cases_and_errors(self):
        exporter = InMemorySpanExporter()
        otel.use_exporter(exporter)
        results = evaluate.RESULTS
        evaluate.RESULTS = Path(self.tmp.name) / "results"
        try:
            evaluate.run_retrieval(self.index, self.client, self.settings, "keyword", only=["permission"])
        finally:
            evaluate.RESULTS = results
        root = next(s for s in exporter.get_finished_spans() if s.name == "docqa eval retrieval")
        cases = [e for e in root.events if e.name == "gen_ai.evaluation.result"]
        self.assertEqual(len(cases), 3)
        self.assertTrue(all(e.attributes["gen_ai.evaluation.score.label"] in ("pass", "fail") for e in cases))
        self.assertIn("docqa.metric.hit_rate", root.attributes)

        exporter.clear()
        with self.assertRaises(ValueError):
            with observe.run("breaks", operation="ask"):
                with observe.step("explode", "tool"):
                    raise ValueError("no such file")
        failed = {s.name: s for s in exporter.get_finished_spans()}
        self.assertEqual(failed["execute_tool explode"].attributes["error.type"], "ValueError")
        self.assertEqual(failed["execute_tool explode"].status.status_code.name, "ERROR")
        self.assertEqual(failed["docqa ask"].status.status_code.name, "ERROR")

    def test_off_means_no_spans_and_the_same_run_file(self):
        otel.use_exporter(None)
        with observe.run("quiet", operation="ask") as run:
            with observe.step("a step", "other") as step:
                step.output = {"ok": True}
        events = [json.loads(line) for line in (self.runs / f"{run.id}.jsonl").read_text().splitlines()]
        self.assertEqual([e["kind"] for e in events], ["run.start", "step.start", "step", "run.end"])
        self.assertNotIn("trace_id", events[0]["attrs"])


if __name__ == "__main__":
    unittest.main()
