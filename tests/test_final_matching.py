"""Step 10 tests: finalised candidate matching.

Checks each requirement separately, alternative skill names, requirements
that name several tools, the list of unmet Must-Have requirements, evidence
for every result, error isolation and the offline similarity fallback.
Candidates are compared with two different job descriptions
(Python Developer and Data Analyst).

These tests use the offline KeywordEmbedder, so they need neither the
embedding model download nor Ollama.

Run:  python -m unittest tests.test_final_matching -v
"""
import copy
import json
import logging
import os
import unittest

from src import matching as m
from src import ranking as rk
from src.job_description import load_job, validate_job
from tests import sample_candidates as sc

ANALYST_JOB_PATH = os.path.join(sc.SAMPLES, "job_data_analyst.json")


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def by_id(outcome):
    return {r["requirement_id"]: r for r in outcome["results"]}


def skill_requirement(text, must_have=True):
    return {"id": "T1", "category": "skill", "requirement": text, "must_have": must_have}


def with_skills(record, skills, extra_lines=()):
    record = copy.deepcopy(record)
    record["cv_info"]["skills"] = list(skills)
    record["cv_text"] += "\n" + "\n".join(extra_lines)
    return record


class FinalMatchingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = m.KeywordEmbedder()
        cls.python_job = load_job()
        with open(ANALYST_JOB_PATH, encoding="utf-8") as f:
            cls.analyst_job = validate_job(json.load(f))

    def match(self, job, record):
        return m.match_candidate(job, record, self.embedder, sc.TODAY)

    def match_one(self, record, req):
        return self.match({"job_title": "Test", "requirements": [req]}, record)["results"][0]


class EachRequirementSeparatelyTests(FinalMatchingTestCase):
    def test_one_result_per_requirement_in_job_order(self):
        for job in (self.python_job, self.analyst_job):
            outcome = self.match(job, sc.strong())
            self.assertEqual([r["requirement_id"] for r in outcome["results"]],
                             [r["id"] for r in job["requirements"]])

    def test_every_result_explains_itself_with_cv_lines(self):
        for job in (self.python_job, self.analyst_job):
            for record in (sc.strong(), sc.partial(), sc.weak(), sc.analyst()):
                for r in self.match(job, record)["results"]:
                    self.assertTrue(r["explanation"])
                    if r["status"] == m.NOT_MET:
                        self.assertEqual(r["evidence"], [m.NO_EVIDENCE])
                    else:
                        for line in r["evidence"]:
                            self.assertIn(line, record["cv_text"],
                                          f"{r['requirement_id']}: evidence not from the CV")


class AlternativeNameTests(FinalMatchingTestCase):
    def test_postgres_counts_as_postgresql(self):
        record = with_skills(sc.analyst(), ["Postgres"], ["Databases: Postgres"])
        result = self.match_one(record, skill_requirement("PostgreSQL databases"))
        self.assertEqual(result["status"], m.MEETS)
        self.assertEqual(result["method"], "rule")
        self.assertIn("Databases: Postgres", result["evidence"])

    def test_github_shows_git(self):
        result = self.match_one(sc.partial(), skill_requirement("Git for version control"))
        self.assertEqual(result["status"], m.MEETS)
        self.assertEqual(result["method"], "rule")

    def test_ms_excel_counts_as_excel(self):
        record = with_skills(sc.analyst(), ["MS Excel"], ["Tools: MS Excel"])
        self.assertEqual(self.match_one(record, skill_requirement("Excel"))["status"], m.MEETS)


class SeveralToolsInOneRequirementTests(FinalMatchingTestCase):
    def test_requirement_parts(self):
        self.assertEqual(m.requirement_parts("Advanced Excel and SQL"),
                         ["Advanced Excel", "SQL"])
        # "or" lists alternatives: one part, not two.
        self.assertEqual(m.requirement_parts("Power BI or Tableau dashboards"), [])
        # Only one tool: nothing to split.
        self.assertEqual(m.requirement_parts("Docker and containerised deployments"), [])

    def test_all_tools_found_meets(self):
        result = by_id(self.match(self.analyst_job, sc.analyst()))["R1"]
        self.assertEqual(result["status"], m.MEETS)

    def test_one_tool_missing_is_partial_and_named(self):
        result = by_id(self.match(self.analyst_job, sc.strong()))["R1"]
        self.assertEqual(result["status"], m.PARTIAL)
        self.assertIn("SQL", result["explanation"])
        self.assertIn(f"{m.NO_EVIDENCE} for: Advanced Excel", result["explanation"])

    def test_tool_only_in_a_wish_line_does_not_count(self):
        record = with_skills(sc.strong(), ["SQL"],
                             ["I would like to learn Excel next year."])
        result = self.match_one(record, skill_requirement("Excel and SQL"))
        self.assertEqual(result["status"], m.PARTIAL)

    def test_one_alternative_is_enough(self):
        record = with_skills(sc.analyst(), ["Tableau"], ["Dashboards: Tableau"])
        result = self.match_one(record, skill_requirement("Power BI or Tableau dashboards"))
        self.assertEqual(result["status"], m.MEETS)


class MustHaveTests(FinalMatchingTestCase):
    def test_candidate_meeting_every_must_have(self):
        outcome = self.match(self.analyst_job, sc.analyst())
        self.assertTrue(outcome["all_must_haves_met"])
        self.assertEqual(outcome["unmet_must_haves"], [])

    def test_unmet_must_haves_are_listed_with_reasons(self):
        outcome = self.match(self.analyst_job, sc.strong())
        self.assertFalse(outcome["all_must_haves_met"])
        unmet = {u["requirement_id"]: u for u in outcome["unmet_must_haves"]}
        self.assertIn("R2", unmet)                       # no Power BI / Tableau
        self.assertIn(m.NO_EVIDENCE, unmet["R2"]["explanation"])
        self.assertEqual([p["requirement_id"] for p in outcome["partial_must_haves"]], ["R1"])

    def test_optional_requirements_are_never_listed_as_must_haves(self):
        outcome = self.match(self.analyst_job, sc.analyst())  # no French (optional)
        self.assertEqual(by_id(outcome)["R8"]["status"], m.NOT_MET)
        listed = [u["requirement_id"] for key in ("unmet_must_haves", "partial_must_haves")
                  for u in outcome[key]]
        self.assertNotIn("R8", listed)

    def test_same_candidate_different_jobs(self):
        python_result = self.match(self.python_job, sc.strong())
        analyst_result = self.match(self.analyst_job, sc.strong())
        self.assertTrue(python_result["all_must_haves_met"])
        self.assertFalse(analyst_result["all_must_haves_met"])

    def test_format_match_lists_unmet_must_haves(self):
        text = m.format_match(self.match(self.analyst_job, sc.strong()))
        self.assertIn("Must-Have requirements NOT satisfied", text)
        self.assertIn("R2 Experience with Power BI or Tableau dashboards", text)

    def test_ranking_of_four_candidates_for_the_analyst_job(self):
        records = [sc.strong(), sc.partial(), sc.weak(), sc.analyst()]
        report = rk.screen_candidates(self.analyst_job, records, self.embedder, sc.TODAY)
        self.assertEqual([c["candidate"]["name"] for c in report["qualified"]], ["Hala Nasser"])
        self.assertEqual(len(report["not_qualified"]), 3)


class ErrorIsolationTests(FinalMatchingTestCase):
    def test_failing_requirement_is_flagged_and_others_still_checked(self):
        original = m.MATCHERS["language"]

        def broken(requirement, profile, embedder=None):
            raise ValueError("unexpected language format")
        m.MATCHERS["language"] = broken
        try:
            outcome = self.match(self.analyst_job, sc.analyst())
        finally:
            m.MATCHERS["language"] = original

        results = by_id(outcome)
        self.assertTrue(results["R5"]["needs_manual_check"])
        self.assertIn("HR should check", results["R5"]["explanation"])
        self.assertEqual(results["R1"]["status"], m.MEETS)  # other requirements fine
        self.assertEqual([r["requirement_id"] for r in outcome["manual_must_haves"]], ["R5"])
        self.assertNotIn("R5", [u["requirement_id"] for u in outcome["unmet_must_haves"]])

        # An unchecked Must-Have sends the candidate to review, not to "not qualified".
        candidate = rk.classify(outcome)
        self.assertEqual(candidate["group"], rk.NEEDS_REVIEW)


class SimilarityFallbackTests(unittest.TestCase):
    def broken_embedder(self, allow_fallback):
        embedder = m.Embedder(allow_fallback=allow_fallback)

        def fail():
            raise OSError("no internet connection")
        embedder._load_model = fail
        return embedder

    def test_keyword_similarity_is_used_when_the_model_is_missing(self):
        embedder = self.broken_embedder(allow_fallback=True)
        score, text = m.best_match(embedder, "SQL databases", ["SQL queries", "Photoshop"])
        self.assertEqual(text, "SQL queries")
        self.assertGreater(score, 0)
        self.assertIn("keyword similarity", embedder.description)
        self.assertIn("no internet", embedder.description)

    def test_without_fallback_the_error_is_raised(self):
        with self.assertRaises(OSError):
            self.broken_embedder(allow_fallback=False).encode(["text"])

    def test_outcome_says_which_similarity_was_used(self):
        outcome = m.match_candidate(load_job(), sc.strong(),
                                    self.broken_embedder(allow_fallback=True), sc.TODAY)
        self.assertIn("keyword similarity", outcome["similarity_method"])

    def test_keyword_similarity_ignores_word_endings(self):
        e = m.KeywordEmbedder()
        same, = [m.cosine_similarity(*e.encode(["data analyst", "data analysis"]))]
        other, = [m.cosine_similarity(*e.encode(["data analyst", "graphic design"]))]
        self.assertAlmostEqual(same, 1.0)
        self.assertEqual(other, 0.0)


if __name__ == "__main__":
    unittest.main()
