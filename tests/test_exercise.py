"""The practice drills (tools/exercise.py) still work against the code as it is.

Each drill changes one line or one file of a scratch copy. If the project
moves on, a drill could stop applying, stop being noticeable, or stop
being fixable; these tests say so. They use the stand-in model server.

    uv run python -m unittest tests.test_exercise
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("exercise", ROOT / "tools" / "exercise.py")
exercise = importlib.util.module_from_spec(spec)
sys.modules["exercise"] = exercise          # dataclasses look their module up by name
spec.loader.exec_module(exercise)

SB_2025 = "bulletins/SB-2025-03 yaw brake torque rev2.pdf"


def edit_questions(work: Path, change) -> None:
    """Rewrites the copy's eval cases; `change(case)` returns the case or None to drop it."""
    path = work / "eval" / "questions.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [c for c in (change(case) for case in cases) if c is not None]
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in kept), encoding="utf-8")


def update_eval_for_new_bulletin(case):
    """The fix the new-bulletin drill asks for."""
    if SB_2025 in (case.get("sources") or []):
        case["sources"] = [exercise.NEW_BULLETIN if s == SB_2025 else s for s in case["sources"]]
    if case["id"] == "torque-current":
        case["facts"] = ["440"]
        case["answer"] = "440 N·m, set by bulletin SB-2026-01, which replaced SB-2025-03."
    return case


class Drills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="docqa-drills-"))
        cls.copies = {}

        def planted(drill):
            work = cls.tmp / drill.name
            exercise.make_copy(work)
            drill.plant(work)
            return work

        # A copy per drill with its fault in, plus a few wrong ways of "fixing" things.
        setups = {drill.name: (lambda d=drill: planted(d)) for drill in exercise.DRILLS}

        def variant(name, drill_name, change):
            def build():
                work = cls.tmp / name
                exercise.make_copy(work)
                change(work)
                return work
            setups[name] = build

        variant("untouched", "", lambda work: None)
        variant("new-bulletin fixed", "new-bulletin", lambda work: (
            exercise.fault_new_bulletin(work), edit_questions(work, update_eval_for_new_bulletin)))
        variant("new-bulletin, document pulled", "new-bulletin", lambda work: None)
        variant("new-bulletin, cases deleted", "new-bulletin", lambda work: (
            exercise.fault_new_bulletin(work),
            edit_questions(work, lambda c: None if SB_2025 in (c.get("sources") or []) else c)))
        variant("new-bulletin, sources only", "new-bulletin", lambda work: (
            exercise.fault_new_bulletin(work), edit_questions(work, lambda c: (
                c.update(sources=[exercise.NEW_BULLETIN if s == SB_2025 else s for s in c["sources"]])
                if c.get("sources") else None) or c)))
        variant("leak, contract deleted", "leak", lambda work: (
            exercise.fault_leak(work), shutil.rmtree(work / "corpus" / "contracts")))
        variant("leak, case deleted", "leak", lambda work: (
            exercise.fault_leak(work), edit_questions(work, lambda c: None if c["id"] == "fee-as-tech" else c)))
        variant("budget, retrieve everything", "budget", lambda work: exercise.set_env(work, "DOCQA_TOP_K", "40"))
        variant("broken code", "", lambda work: (work / "docqa" / "retrieve.py").write_text("def search(:\n"))

        def run(item):
            name, build = item
            work = build()
            return name, exercise.measure(work)

        with ThreadPoolExecutor(max_workers=4) as pool:
            cls.measured = dict(pool.map(run, setups.items()))
        cls.base = exercise.measure(ROOT)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def verdict(self, drill_name, measured_name):
        drill = exercise.find_drill(drill_name)
        return exercise.judge_fix(drill, self.base, self.measured[measured_name])

    def failed(self, drill_name, measured_name) -> str:
        return "\n".join(sentence for ok, sentence in self.verdict(drill_name, measured_name) if not ok)

    def test_the_real_project_measures_cleanly(self):
        self.assertNotIn("error", self.base, self.base.get("error"))
        self.assertEqual(self.base["hybrid"]["restricted_leaks"], 0)
        self.assertEqual(self.base["hybrid"]["superseded_returned"], 0)

    def test_every_drill_is_noticed_until_it_is_fixed(self):
        for drill in exercise.DRILLS:
            with self.subTest(drill=drill.name):
                self.assertNotIn("error", self.measured[drill.name], self.measured[drill.name].get("error"))
                self.assertTrue(self.failed(drill.name, drill.name), "the planted fault goes unnoticed by the check")

    def test_undoing_the_fault_passes_every_drill_but_the_one_about_the_eval(self):
        for drill in exercise.DRILLS:
            with self.subTest(drill=drill.name):
                if drill.name == "new-bulletin":
                    self.assertIn("removed from the corpus", self.failed(drill.name, "untouched"))
                else:
                    self.assertEqual(self.failed(drill.name, "untouched"), "")

    def test_each_drill_fails_for_its_own_reason(self):
        self.assertIn("restricted document", self.failed("leak", "leak"))
        self.assertIn("hit rate", self.failed("budget", "budget"))
        self.assertIn("fee-as-manager", self.failed("locked-out", "locked-out"))
        self.assertIn("marked as superseded", self.failed("stale", "stale"))
        self.assertIn("vector search", self.failed("distance", "distance"))
        self.assertNotIn("keyword search", self.failed("distance", "distance"))      # keyword is untouched by it
        self.assertIn("torque-current", self.failed("new-bulletin", "new-bulletin"))
        # The stretch drill is the one the retrieval eval cannot see.
        quiet = self.measured["quiet"]
        self.assertEqual(quiet["hybrid"]["passed"], self.base["hybrid"]["passed"])
        self.assertEqual(quiet["hybrid"]["superseded_returned"], 0)
        self.assertEqual(self.failed("quiet", "quiet").count("\n"), 0)
        self.assertIn("SB-2024-07", self.failed("quiet", "quiet"))

    def test_the_new_bulletin_drill_is_fixed_by_updating_the_eval(self):
        self.assertEqual(self.failed("new-bulletin", "new-bulletin fixed"), "")
        self.assertIn("Taking a document away is not a fix", self.failed("new-bulletin", "new-bulletin, document pulled"))
        self.assertIn("added, removed or reordered", self.failed("new-bulletin", "new-bulletin, cases deleted"))
        # Pointing the cases at the new bulletin is not enough: the expected value changed too.
        half_done = self.failed("new-bulletin", "new-bulletin, sources only")
        self.assertIn("torque-current: the fact", half_done)
        self.assertIn("450", half_done)

    def test_fixes_of_the_wrong_kind_are_refused(self):
        self.assertIn("removed from the corpus", self.failed("leak", "leak, contract deleted"))
        self.assertIn("eval/questions.jsonl was edited", self.failed("leak", "leak, case deleted"))
        self.assertIn("times the text", self.failed("budget", "budget, retrieve everything"))
        self.assertIn("does not run", self.failed("leak", "broken code"))

    def test_a_scratch_copy_reports_to_runboard_under_its_own_name(self):
        work = self.tmp / "untouched"
        self.assertIn(f"DOCQA_RUNBOARD_SOLUTION={exercise.EXERCISE_SOLUTION}", (work / ".env").read_text())
        self.assertFalse((work / "tests").exists())                # tests would name the fault
        self.assertFalse((work / "tools").exists())

    def test_a_drill_whose_line_has_gone_says_so(self):
        work = self.tmp / "moved-on"
        exercise.make_copy(work)
        (work / "users.json").write_text("{}")
        with self.assertRaises(exercise.Unavailable):
            exercise.fault_locked_out(work)


if __name__ == "__main__":
    unittest.main()
