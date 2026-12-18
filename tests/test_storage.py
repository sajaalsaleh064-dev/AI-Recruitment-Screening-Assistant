"""Step 12 tests: organising and saving the results (SQLite).

Every test uses a temporary database, so nothing is written to data/.

Run:  python -m unittest tests.test_storage -v
"""
import logging
import os
import sqlite3
from contextlib import closing
import tempfile
import unittest

import pandas as pd

from src import storage as st
from src.ranking import NOT_QUALIFIED, QUALIFIED, rank_candidates
from tests import test_pipeline as tp


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


JOB = tp.PYTHON_JOB  # R1 Python (Must-Have), R2 Docker (Preferred)


def record(name, email, skills_text, cv_file, extracted_at="2026-12-01T10:00:00+00:00",
           sha=None):
    return {
        "message_id": f"msg-{name}",
        "candidate": {"name_from_email": name, "email_from_email": email,
                      "emails_in_cv": [], "phones_in_cv": ["+962 7 9000 0000"]},
        "email_subject": "Python Developer application",
        "cv_file": cv_file, "original_filename": os.path.basename(cv_file),
        "file_type": "docx", "cv_sha256": sha or f"sha-{cv_file}",
        "record_file": cv_file.replace(".docx", ".json"),
        "extraction": {"status": "ok"},
        "cv_text": f"{name}\nSkills: {skills_text}",
        "cv_info": {"name": name, "skills": skills_text.split(", ")},
        "job_id": JOB["job_id"], "extracted_at": extracted_at,
    }


def screen(records, shortlist_size=20):
    outcomes = [tp.fake_match(JOB, r) for r in records]
    return rank_candidates(outcomes, JOB["job_title"], shortlist_size, JOB)


class StorageTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "out", "screening.db")
        self.records = [
            record("Sara", "sara@example.com", "Python, Docker", "data/cvs/m1_sara.docx"),
            record("Omar", "omar@example.com", "Python", "data/cvs/m2_omar.docx"),
            record("Rana", "rana@example.com", "Photoshop", "data/cvs/m3_rana.docx"),
        ]
        self.report = screen(self.records)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, records=None, report=None):
        return st.save_screening(JOB, records or self.records, report or self.report, self.db)

    def candidate_by_name(self, name):
        return next(c for c in st.get_candidates(JOB["job_id"], path=self.db)
                    if c["name"] == name)


class SaveAndLoadTests(StorageTestCase):
    def test_everything_is_stored_and_loaded_back(self):
        self.assertEqual(self.save(), 3)
        jobs = st.list_jobs(self.db)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["candidates"], 3)
        self.assertEqual([r["id"] for r in jobs[0]["must_have"]], ["R1"])
        self.assertEqual([r["id"] for r in jobs[0]["preferred"]], ["R2"])

    def test_candidates_come_back_in_report_order(self):
        self.save()
        rows = st.get_candidates(JOB["job_id"], path=self.db)
        self.assertEqual([r["name"] for r in rows], ["Sara", "Omar", "Rana"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, None])
        self.assertEqual(rows[2]["group"], NOT_QUALIFIED)
        self.assertEqual(rows[2]["failed_must_haves"], ["R1"])

    def test_original_cv_file_is_kept_for_each_candidate(self):
        self.save()
        sara = self.candidate_by_name("Sara")
        self.assertEqual(sara["cv_file"], "data/cvs/m1_sara.docx")
        self.assertEqual(sara["original_filename"], "m1_sara.docx")
        self.assertEqual(sara["message_id"], "msg-Sara")
        self.assertEqual(sara["phones"], ["+962 7 9000 0000"])
        self.assertEqual(sara["cv_info"]["skills"], ["Python", "Docker"])

    def test_results_and_evidence_per_requirement(self):
        self.save()
        sara = st.get_candidate(self.candidate_by_name("Sara")["id"], self.db)
        self.assertEqual([r["requirement_id"] for r in sara["results"]], ["R1", "R2"])
        self.assertTrue(sara["results"][0]["must_have"])
        self.assertIsInstance(sara["results"][0]["evidence"], list)
        self.assertEqual(sara["group"], QUALIFIED)

    def test_filters_and_table(self):
        self.save(report=screen(self.records, shortlist_size=1))
        shortlisted = st.get_candidates(JOB["job_id"], shortlisted_only=True, path=self.db)
        self.assertEqual([c["name"] for c in shortlisted], ["Sara"])
        not_qualified = st.get_candidates(JOB["job_id"], group=NOT_QUALIFIED, path=self.db)
        self.assertEqual([c["name"] for c in not_qualified], ["Rana"])
        table = st.candidates_dataframe(JOB["job_id"], self.db)
        self.assertIsInstance(table, pd.DataFrame)
        self.assertEqual(list(table["name"]), ["Sara", "Omar", "Rana"])

    def test_statistics(self):
        self.save()
        stats = st.statistics(JOB["job_id"], self.db)
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["groups"][QUALIFIED], 2)
        self.assertEqual(stats["hr_decisions"], {"pending": 3})

    def test_database_is_a_normal_sqlite_file(self):
        self.save()
        with closing(sqlite3.connect(self.db)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM match_results").fetchone()[0]
        self.assertEqual(count, 6)  # 3 candidates x 2 requirements


class NoDuplicateTests(StorageTestCase):
    def test_saving_the_same_screening_twice_does_not_duplicate(self):
        self.save()
        ids = {c["name"]: c["id"] for c in st.get_candidates(JOB["job_id"], path=self.db)}
        self.save()
        again = st.get_candidates(JOB["job_id"], path=self.db)
        self.assertEqual(len(again), 3)
        self.assertEqual({c["name"]: c["id"] for c in again}, ids)  # same ids
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM match_results").fetchone()[0], 6)

    def test_new_cv_from_the_same_candidate_updates_the_record(self):
        self.save()
        sara_id = self.candidate_by_name("Sara")["id"]
        newer = record("Sara", "SARA@example.com", "Python", "data/cvs/m9_sara_v2.docx",
                       extracted_at="2026-12-05T10:00:00+00:00")
        self.save([newer], screen([newer]))
        sara = self.candidate_by_name("Sara")
        self.assertEqual(sara["id"], sara_id)
        self.assertEqual(sara["cv_file"], "data/cvs/m9_sara_v2.docx")
        self.assertEqual(len(st.get_candidates(JOB["job_id"], path=self.db)), 3)

    def test_latest_per_candidate(self):
        old = record("Sara", "sara@example.com", "Python", "a.docx",
                     extracted_at="2026-12-01T10:00:00+00:00")
        new = record("Sara", "sara@example.com", "Python, Docker", "b.docx",
                     extracted_at="2026-12-02T10:00:00+00:00")
        other_job = dict(record("Sara", "sara@example.com", "Python", "c.docx"),
                         job_id="data-analyst")
        kept, superseded = st.latest_per_candidate([new, old, other_job])
        self.assertEqual({r["cv_file"] for r in kept}, {"b.docx", "c.docx"})
        self.assertEqual([r["cv_file"] for r in superseded], ["a.docx"])

    def test_candidate_without_email_is_identified_by_cv(self):
        a = record("X", "", "Python", "a.docx", sha="same")
        b = record("X", "", "Python", "b.docx", sha="same")
        c = record("Y", "", "Python", "c.docx", sha="different")
        self.assertEqual(st.candidate_key(a), st.candidate_key(b))
        self.assertNotEqual(st.candidate_key(a), st.candidate_key(c))


class HrDecisionTests(StorageTestCase):
    def test_decision_is_saved(self):
        self.save()
        sara_id = self.candidate_by_name("Sara")["id"]
        st.set_hr_decision(sara_id, "shortlist", "Call on Monday", self.db)
        sara = st.get_candidate(sara_id, self.db)
        self.assertEqual(sara["hr_decision"], "shortlist")
        self.assertEqual(sara["hr_note"], "Call on Monday")
        self.assertIsNotNone(sara["hr_updated_at"])

    def test_screening_again_keeps_hr_decision(self):
        self.save()
        rana_id = self.candidate_by_name("Rana")["id"]
        st.set_hr_decision(rana_id, "review_later", path=self.db)
        self.save()
        self.assertEqual(st.get_candidate(rana_id, self.db)["hr_decision"], "review_later")

    def test_invalid_decision_or_candidate(self):
        self.save()
        with self.assertRaises(st.StorageError):
            st.set_hr_decision(self.candidate_by_name("Sara")["id"], "hire", path=self.db)
        with self.assertRaises(st.StorageError):
            st.set_hr_decision(9999, "reject", path=self.db)
        with self.assertRaises(st.StorageError):
            st.get_candidate(9999, self.db)


class WorkflowStorageTests(tp.WorkflowTestCase):
    """The automated workflow fills the database."""

    def test_run_stores_candidates_without_duplicates(self):
        self.run_workflow(tp.standard_inbox())
        self.assertEqual(len(st.get_candidates("python-developer", path=self.paths.db_path)), 1)
        self.assertEqual(len(st.get_candidates("data-analyst", path=self.paths.db_path)), 1)

        # Sara sends an updated CV in a new email: still one candidate.
        inbox = tp.FakeGmail(
            [tp.gmail_message("m9", "Sara Ali <sara@example.com>",
                              "Updated CV - Python Developer", "New version attached.",
                              [("Sara_CV_2.docx", tp.DOCX_MIME, "a9")])],
            {"a9": tp.cv_bytes("Sara Ali", "Python, Docker, AWS")})
        summary, reports = self.run_workflow(inbox)
        self.assertEqual(summary.older_cvs_replaced, 1)
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)
        rows = st.get_candidates("python-developer", path=self.paths.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["original_filename"], "Sara_CV_2.docx")
        self.assertEqual(summary.reports["python-developer"]["stored_in_database"], 1)

    def test_database_problem_does_not_stop_the_run(self):
        os.makedirs(self.paths.db_path)  # a folder where the file should be
        summary, reports = self.run_workflow(tp.standard_inbox())
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)
        self.assertTrue(any("Database error" in i["message"] for i in summary.issues))


if __name__ == "__main__":
    unittest.main()
