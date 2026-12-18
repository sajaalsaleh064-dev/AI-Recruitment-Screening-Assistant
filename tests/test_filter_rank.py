"""Step 11 tests: filtering and ranking candidates.

Must-Have vs Preferred requirements, ranking qualified candidates by the
remaining (Preferred) requirements, the configurable shortlist, keeping
unqualified candidates for HR, and the pandas table / CSV for the interface.

Runs offline (no embedding model, no Ollama).

Run:  python -m unittest tests.test_filter_rank -v
"""
import json
import logging
import os
import tempfile
import unittest

import pandas as pd

from src import matching as m
from src import ranking as rk
from src.job_description import validate_job
from src.matching import MEETS, NOT_MET, PARTIAL
from tests import sample_candidates as sc


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def result(req_id, status, must_have):
    return {"requirement_id": req_id, "category": "skill", "requirement": f"Req {req_id}",
            "must_have": must_have, "status": status, "evidence": ["line"],
            "similarity": None, "method": "rule", "explanation": "because",
            "needs_manual_check": False}


def outcome(name, statuses):
    """statuses: list of (status, must_have) in requirement order R1, R2, ..."""
    results = [result(f"R{i}", status, must) for i, (status, must) in
               enumerate(statuses, start=1)]
    counts = [r["status"] for r in results]
    return {"candidate": {"name": name, "email": f"{name.lower()}@example.com",
                          "cv_file": f"data/cvs/{name.lower()}.pdf"},
            "job_title": "Test job", "analysed": True, "results": results,
            "summary": {"meets": counts.count(MEETS),
                        "partially_meets": counts.count(PARTIAL),
                        "does_not_meet": counts.count(NOT_MET)}}


def names(group):
    return [c["candidate"]["name"] for c in group]


M, P, N = MEETS, PARTIAL, NOT_MET
MUST, PREF = True, False

# One Must-Have (R1) and three Preferred requirements (R2-R4).
CANDIDATES = [
    outcome("Ali", [(M, MUST), (M, PREF), (N, PREF), (N, PREF)]),    # preferred 33.3
    outcome("Basma", [(M, MUST), (M, PREF), (M, PREF), (M, PREF)]),  # preferred 100
    outcome("Dana", [(M, MUST), (M, PREF), (M, PREF), (P, PREF)]),   # preferred 83.3
    outcome("Fadi", [(P, MUST), (M, PREF), (M, PREF), (M, PREF)]),   # needs review
    outcome("Hani", [(N, MUST), (M, PREF), (M, PREF), (M, PREF)]),   # not qualified
]


class PreferredScoreTests(unittest.TestCase):
    def test_only_preferred_requirements_count(self):
        results = CANDIDATES[0]["results"]
        self.assertEqual(rk.calculate_preferred_score(results), 33.3)

    def test_partial_counts_half(self):
        self.assertEqual(rk.calculate_preferred_score(
            [result("R1", M, MUST), result("R2", P, PREF)]), 50)

    def test_job_without_preferred_requirements(self):
        self.assertIsNone(rk.calculate_preferred_score([result("R1", M, MUST)]))

    def test_must_have_and_preferred_counted_separately(self):
        c = rk.classify(CANDIDATES[2])
        self.assertEqual(c["must_haves"], {"total": 1, "met": 1, "partially_met": 0,
                                           "not_met": 0})
        self.assertEqual(c["preferred"], {"total": 3, "met": 2, "partially_met": 1,
                                          "not_met": 0})


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.report = rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=2)

    def test_only_candidates_meeting_every_must_have_are_qualified(self):
        self.assertEqual(sorted(names(self.report["qualified"])), ["Ali", "Basma", "Dana"])

    def test_qualified_ranked_by_preferred_requirements(self):
        self.assertEqual(names(self.report["qualified"]), ["Basma", "Dana", "Ali"])
        self.assertEqual([c["rank"] for c in self.report["qualified"]], [1, 2, 3])

    def test_more_preferred_requirements_met_ranks_higher(self):
        # Both meet every Must-Have; only the Preferred requirement differs.
        report = rk.rank_candidates([
            outcome("Zaid", [(M, MUST), (M, PREF)]),
            outcome("Yara", [(M, MUST), (N, PREF)]),
        ], "Job")
        self.assertEqual(names(report["qualified"]), ["Zaid", "Yara"])

    def test_unqualified_candidates_are_kept_for_hr(self):
        self.assertEqual(names(self.report["needs_review"]), ["Fadi"])
        self.assertEqual(names(self.report["not_qualified"]), ["Hani"])
        self.assertEqual(self.report["total_candidates"], 5)
        self.assertEqual(self.report["statistics"],
                         {"qualified": 3, "needs_review": 1, "not_qualified": 1,
                          "shortlisted": 2})

    def test_not_qualified_sorted_by_fewest_missing_must_haves(self):
        report = rk.rank_candidates([
            outcome("Two", [(N, MUST), (N, MUST), (M, PREF)]),
            outcome("One", [(N, MUST), (M, MUST), (N, PREF)]),
        ], "Job")
        self.assertEqual(names(report["not_qualified"]), ["One", "Two"])
        self.assertIsNone(report["not_qualified"][0]["rank"])


class ShortlistTests(unittest.TestCase):
    def test_shortlist_size_is_configurable(self):
        report = rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=2)
        self.assertEqual([s["name"] for s in report["shortlist"]], ["Basma", "Dana"])
        self.assertEqual([c["shortlisted"] for c in report["qualified"]],
                         [True, True, False])

    def test_zero_means_every_qualified_candidate(self):
        report = rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=0)
        self.assertEqual(len(report["shortlist"]), 3)

    def test_default_is_top_20(self):
        many = [outcome(f"C{i:02d}", [(M, MUST), (M if i % 2 else N, PREF)])
                for i in range(25)]
        report = rk.rank_candidates(many, "Job")
        self.assertEqual(report["shortlist_size"], 20)
        self.assertEqual(len(report["shortlist"]), 20)
        self.assertEqual(report["statistics"]["qualified"], 25)

    def test_only_qualified_candidates_can_be_shortlisted(self):
        report = rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=10)
        self.assertNotIn("Fadi", [s["name"] for s in report["shortlist"]])
        self.assertNotIn("Hani", [s["name"] for s in report["shortlist"]])

    def test_report_text_shows_the_shortlist(self):
        text = rk.format_report(rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=2))
        self.assertIn("SHORTLIST (top 2): #1 Basma, #2 Dana", text)
        self.assertIn("SHORTLISTED", text)


class TableTests(unittest.TestCase):
    def setUp(self):
        self.report = rk.rank_candidates(CANDIDATES, "Test job", shortlist_size=2)

    def test_table_has_one_row_per_candidate_in_report_order(self):
        table = rk.candidates_table(self.report)
        self.assertIsInstance(table, pd.DataFrame)
        self.assertEqual(list(table.columns), rk.TABLE_COLUMNS)
        self.assertEqual(list(table["name"]), ["Basma", "Dana", "Ali", "Fadi", "Hani"])
        self.assertEqual(table.loc[4, "missing_must_haves"], "R1")
        self.assertEqual(table.loc[0, "must_haves_met"], "1/1")
        self.assertTrue(pd.isna(table.loc[3, "rank"]))

    def test_shortlist_table(self):
        self.assertEqual(list(rk.shortlist_table(self.report)["name"]), ["Basma", "Dana"])

    def test_csv_and_json_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = rk.save_report_csv(self.report, os.path.join(folder, "r", "job.csv"))
            json_path = rk.save_report(self.report, os.path.join(folder, "r", "job.json"))
            loaded = pd.read_csv(csv_path, encoding="utf-8-sig")
            self.assertEqual(list(loaded["name"]), ["Basma", "Dana", "Ali", "Fadi", "Hani"])
            again = rk.load_report(json_path)
            self.assertEqual(again["shortlist"], json.loads(json.dumps(self.report["shortlist"])))
            self.assertTrue(rk.candidates_table(again).equals(rk.candidates_table(self.report)))

    def test_empty_report_gives_an_empty_table(self):
        table = rk.candidates_table(rk.rank_candidates([], "Job"))
        self.assertTrue(table.empty)
        self.assertEqual(list(table.columns), rk.TABLE_COLUMNS)


class RealCandidatesTests(unittest.TestCase):
    """The four sample CVs against the Data Analyst job (keyword similarity)."""

    def test_filter_and_rank_sample_candidates(self):
        with open(os.path.join(sc.SAMPLES, "job_data_analyst.json"), encoding="utf-8") as f:
            job = validate_job(json.load(f))
        records = [sc.strong(), sc.partial(), sc.weak(), sc.analyst()]
        report = rk.screen_candidates(job, records, m.KeywordEmbedder(), sc.TODAY,
                                      shortlist_size=20)
        self.assertEqual([s["name"] for s in report["shortlist"]], ["Hala Nasser"])
        self.assertEqual([r["id"] for r in report["requirements"]["must_have"]],
                         ["R1", "R2", "R3", "R4", "R5"])
        self.assertEqual([r["id"] for r in report["requirements"]["preferred"]],
                         ["R6", "R7", "R8"])
        table = rk.candidates_table(report)
        self.assertEqual(len(table), 4)
        self.assertEqual(table.loc[0, "name"], "Hala Nasser")


if __name__ == "__main__":
    unittest.main()
