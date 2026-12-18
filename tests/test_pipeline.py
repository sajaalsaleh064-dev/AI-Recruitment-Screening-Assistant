"""Tests for the automated screening workflow (src/pipeline.py).

Everything runs offline: Gmail, the LLM and the matcher are replaced by
fakes, and all files are written to a temporary folder.

Run:  python -m unittest tests.test_pipeline -v
"""
import base64
import io
import json
import logging
import os
import tempfile
import unittest

import httplib2
from docx import Document
from googleapiclient.errors import HttpError

from src import pipeline
from src.job_description import job_for_email, load_jobs
from src.matching import MEETS, NOT_MET
from src.ollama_client import OllamaError
from src.text_extractor import load_cv_records

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

PYTHON_JOB = {
    "job_id": "python-developer", "job_title": "Python Developer",
    "keywords": ["python engineer"],
    "requirements": [
        {"id": "R1", "category": "skill", "requirement": "Python", "must_have": True},
        {"id": "R2", "category": "skill", "requirement": "Docker", "must_have": False},
    ],
}
ANALYST_JOB = {
    "job_id": "data-analyst", "job_title": "Data Analyst",
    "requirements": [
        {"id": "R1", "category": "skill", "requirement": "SQL", "must_have": True},
    ],
}


def setUpModule():
    logging.disable(logging.CRITICAL)  # the expected warnings are not interesting here


def tearDownModule():
    logging.disable(logging.NOTSET)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
def make_docx(text):
    document = Document()
    for line in text.split("\n"):
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def cv_bytes(name, skill):
    return make_docx(f"{name}\nSoftware professional based in Amman.\n"
                     f"Skills: {skill}, Git, communication\n"
                     "Experience: 2021 - 2024 developer at Example Co.")


def b64(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def b64_text(text):
    return b64(text.encode("utf-8"))


def gmail_message(msg_id, sender, subject, body, files):
    """files: list of (filename, mime, attachment_id)."""
    parts = [{"mimeType": "text/plain", "filename": "", "body": {"data": b64_text(body)}}]
    for filename, mime, att_id in files:
        parts.append({"mimeType": mime, "filename": filename,
                      "body": {"attachmentId": att_id, "size": 1000}})
    return {"id": msg_id, "threadId": f"t-{msg_id}",
            "payload": {"mimeType": "multipart/mixed",
                        "headers": [{"name": "From", "value": sender},
                                    {"name": "Subject", "value": subject}],
                        "parts": parts}}


class FakeRequest:
    def __init__(self, result=None, error=None):
        self._result, self._error = result, error

    def execute(self):
        if self._error:
            raise self._error
        return self._result


class FakeGmail:
    """Imitates messages().list / get and messages().attachments().get."""

    def __init__(self, messages, files, failing_attachments=(), list_error=None):
        self.messages_by_id = {m["id"]: m for m in messages}
        self.files = files
        self.failing = set(failing_attachments)
        self.list_error = list_error
        self._in_attachments = False

    def users(self):
        return self

    def messages(self):
        self._in_attachments = False
        return self

    def attachments(self):
        self._in_attachments = True
        return self

    def list(self, userId, q, maxResults, pageToken=None):
        if self.list_error:
            return FakeRequest(error=self.list_error)
        return FakeRequest({"messages": [{"id": i} for i in self.messages_by_id]})

    def get(self, userId, id, format=None, messageId=None):
        if self._in_attachments:
            if id in self.failing:
                return FakeRequest(error=HttpError(httplib2.Response({"status": 503}),
                                                   b"temporarily unavailable"))
            return FakeRequest({"data": b64(self.files[id])})
        return FakeRequest(self.messages_by_id[id])


def fake_llm():
    def llm(system_prompt, user_prompt, schema):
        llm.calls += 1
        return {"name": None, "skills": ["Python", "SQL", "Git"], "work_experience": [],
                "education": [], "languages": [], "certifications": [],
                "stated_years_experience": None}
    llm.calls = 0
    return llm


def fake_match(job, record, embedder=None):
    """Meets a requirement when its text appears in the CV, otherwise not."""
    candidate = {"name": record["candidate"]["name_from_email"] or "Unknown",
                 "email": record["candidate"]["email_from_email"],
                 "message_id": record.get("message_id"), "cv_file": record.get("cv_file")}
    outcome = {"candidate": candidate, "job_title": job["job_title"], "analysed": False,
               "results": [], "summary": {}}
    if not record.get("cv_info"):
        outcome["note"] = "Needs manual review by HR."
        return outcome
    for req in job["requirements"]:
        met = req["requirement"].lower() in record["cv_text"].lower()
        outcome["results"].append({
            "requirement_id": req["id"], "requirement": req["requirement"],
            "category": req["category"], "must_have": req["must_have"],
            "status": MEETS if met else NOT_MET,
            "explanation": "", "evidence": [], "similarity": None, "method": "rule"})
    statuses = [r["status"] for r in outcome["results"]]
    outcome.update(analysed=True, summary={"meets": statuses.count(MEETS),
                                           "partially_meets": 0,
                                           "does_not_meet": statuses.count(NOT_MET)})
    return outcome


def ollama_ok():
    return None


def ollama_down():
    raise OllamaError("Cannot reach Ollama at http://localhost:11434")


# ---------------------------------------------------------------------------
# Test base: a temporary project folder
# ---------------------------------------------------------------------------
class WorkflowTestCase(unittest.TestCase):
    jobs = (PYTHON_JOB, ANALYST_JOB)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.paths = pipeline.WorkflowPaths(
            job_dir=os.path.join(root, "job"),
            processed_ids=os.path.join(root, "data", "processed_ids.json"),
            cv_dir=os.path.join(root, "data", "cvs"),
            records_dir=os.path.join(root, "data", "extracted"),
            reports_dir=os.path.join(root, "data", "reports"),
            summary_path=os.path.join(root, "data", "last_run.json"),
            db_path=os.path.join(root, "data", "screening.db"))
        os.makedirs(self.paths.job_dir)
        for job in self.jobs:
            with open(os.path.join(self.paths.job_dir, f"{job['job_id']}.json"), "w") as f:
                json.dump(job, f)

    def tearDown(self):
        self.tmp.cleanup()

    def run_workflow(self, service, llm=None, check_llm=ollama_ok, match_fn=fake_match,
                     use_gmail=True):
        self.llm = llm or fake_llm()
        return pipeline.run_screening(use_gmail=use_gmail, service=service, llm=self.llm,
                                      check_llm=check_llm, match_fn=match_fn,
                                      paths=self.paths)

    def processed_ids(self):
        if not os.path.exists(self.paths.processed_ids):
            return set()
        with open(self.paths.processed_ids) as f:
            return set(json.load(f))


def standard_inbox(**kwargs):
    messages = [
        gmail_message("m1", "Sara Ali <sara@example.com>", "Application for Python Developer",
                      "Please find my CV attached.", [("Sara_CV.docx", DOCX_MIME, "a1")]),
        gmail_message("m2", "Noor <noor@example.com>", "Application - Data Analyst",
                      "My CV is attached.", [("noor.docx", DOCX_MIME, "a2")]),
        gmail_message("m3", "Ali <ali@example.com>", "Python Developer application",
                      "CV attached.", [("broken.pdf", "application/pdf", "a3"),
                                       ("photo.png", "image/png", "a4")]),
    ]
    files = {"a1": cv_bytes("Sara Ali", "Python, Docker"),
             "a2": cv_bytes("Noor Saleh", "SQL, Excel"),
             "a3": b"this is not really a pdf", "a4": b"png"}
    return FakeGmail(messages, files, **kwargs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class FullWorkflowTests(WorkflowTestCase):
    def test_gmail_to_ranked_reports_in_one_run(self):
        summary, reports = self.run_workflow(standard_inbox())

        self.assertEqual(summary.gmail["status"], "ok")
        self.assertEqual(summary.emails_found, 3)
        self.assertEqual(summary.emails_processed, 3)
        self.assertEqual(summary.cvs_saved, 2)
        self.assertEqual(summary.files_skipped, 2)  # corrupted PDF + PNG
        self.assertEqual(summary.ai["analysed"], 2)
        self.assertEqual(self.processed_ids(), {"m1", "m2", "m3"})

        python_report = reports["python-developer"]
        self.assertEqual(python_report["total_candidates"], 1)
        self.assertEqual(python_report["qualified"][0]["candidate"]["email"], "sara@example.com")
        self.assertEqual(python_report["qualified"][0]["rank"], 1)
        analyst_report = reports["data-analyst"]
        self.assertEqual(analyst_report["qualified"][0]["candidate"]["email"], "noor@example.com")

    def test_each_cv_is_linked_to_the_job_named_in_the_email(self):
        self.run_workflow(standard_inbox())
        jobs = {r["candidate"]["email_from_email"]: r["job_id"]
                for r in load_cv_records(self.paths.records_dir)}
        self.assertEqual(jobs, {"sara@example.com": "python-developer",
                                "noor@example.com": "data-analyst"})

    def test_reports_and_run_summary_are_saved(self):
        summary, _ = self.run_workflow(standard_inbox())
        for job_id in ("python-developer", "data-analyst"):
            path = os.path.join(self.paths.reports_dir, f"{job_id}.json")
            with open(path) as f:
                self.assertEqual(json.load(f)["job_id"], job_id)
            self.assertTrue(os.path.exists(
                os.path.join(self.paths.reports_dir, f"{job_id}.csv")))
        self.assertEqual(summary.reports["python-developer"]["shortlisted"], 1)
        with open(self.paths.summary_path) as f:
            saved = json.load(f)
        self.assertEqual(saved["cvs_saved"], 2)
        self.assertIsNotNone(saved["finished_at"])
        self.assertIn("SCREENING RUN SUMMARY", pipeline.format_run_summary(summary))

    def test_invalid_files_are_reported_not_fatal(self):
        summary, _ = self.run_workflow(standard_inbox())
        problems = " ".join(i["item"] + i["message"] for i in summary.issues)
        self.assertIn("broken.pdf", problems)
        self.assertIn("photo.png", problems)


class NoDuplicateTests(WorkflowTestCase):
    def test_second_run_does_not_process_anything_again(self):
        self.run_workflow(standard_inbox())
        summary, reports = self.run_workflow(standard_inbox())
        self.assertEqual(summary.emails_found, 0)
        self.assertEqual(summary.cvs_saved, 0)
        self.assertEqual(self.llm.calls, 0)  # CVs already analysed are not sent again
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)

    def test_same_cv_sent_twice_is_stored_once(self):
        same_cv = cv_bytes("Sara Ali", "Python")
        inbox = FakeGmail(
            [gmail_message("m1", "Sara <sara@example.com>", "Python Developer application",
                           "CV attached", [("cv.docx", DOCX_MIME, "a1")]),
             gmail_message("m2", "Sara <sara@example.com>", "Re: Python Developer application",
                           "Sending again", [("cv (1).docx", DOCX_MIME, "a2")])],
            {"a1": same_cv, "a2": same_cv})
        summary, reports = self.run_workflow(inbox)
        self.assertEqual(summary.cvs_saved, 1)
        self.assertEqual(summary.duplicate_cvs, 1)
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)
        self.assertEqual(len(os.listdir(self.paths.cv_dir)), 1)  # duplicate file removed
        self.assertEqual(self.processed_ids(), {"m1", "m2"})

    def test_same_cv_for_two_different_jobs_is_kept_for_both(self):
        same_cv = cv_bytes("Sara Ali", "Python, SQL")
        inbox = FakeGmail(
            [gmail_message("m1", "Sara <sara@example.com>", "Python Developer application",
                           "CV attached", [("cv.docx", DOCX_MIME, "a1")]),
             gmail_message("m2", "Sara <sara@example.com>", "Data Analyst application",
                           "CV attached", [("cv.docx", DOCX_MIME, "a2")])],
            {"a1": same_cv, "a2": same_cv})
        summary, _ = self.run_workflow(inbox)
        self.assertEqual(summary.cvs_saved, 2)
        self.assertEqual(summary.duplicate_cvs, 0)


class ErrorHandlingTests(WorkflowTestCase):
    def test_temporary_download_error_is_retried_next_run(self):
        summary, _ = self.run_workflow(standard_inbox(failing_attachments={"a1"}))
        self.assertEqual(summary.emails_to_retry, 1)
        self.assertNotIn("m1", self.processed_ids())
        self.assertEqual(summary.cvs_saved, 1)  # the other emails still worked

        summary, reports = self.run_workflow(standard_inbox())
        self.assertEqual(summary.emails_found, 1)
        self.assertEqual(summary.cvs_saved, 1)
        self.assertIn("m1", self.processed_ids())
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)

    def test_gmail_failure_still_screens_the_stored_cvs(self):
        self.run_workflow(standard_inbox())
        error = HttpError(httplib2.Response({"status": 500}), b"server error")
        summary, reports = self.run_workflow(standard_inbox(list_error=error))
        self.assertEqual(summary.gmail["status"], "failed")
        self.assertEqual(reports["python-developer"]["total_candidates"], 1)

    def test_offline_mode_does_not_touch_gmail(self):
        summary, reports = self.run_workflow(service=None, use_gmail=False)
        self.assertEqual(summary.gmail["status"], "skipped")
        self.assertEqual(reports["python-developer"]["total_candidates"], 0)

    def test_ollama_down_keeps_cvs_for_manual_review(self):
        summary, reports = self.run_workflow(standard_inbox(), check_llm=ollama_down)
        self.assertEqual(summary.ai["status"], "skipped")
        self.assertEqual(summary.cvs_saved, 2)
        self.assertEqual(reports["python-developer"]["needs_review"][0]["candidate"]["email"],
                         "sara@example.com")
        # When Ollama is back, the stored CVs are analysed on the next run.
        summary, reports = self.run_workflow(None, use_gmail=False)
        self.assertEqual(summary.ai["analysed"], 2)
        self.assertEqual(len(reports["python-developer"]["qualified"]), 1)

    def test_one_failing_llm_answer_does_not_stop_the_others(self):
        good = fake_llm()

        def flaky(system_prompt, user_prompt, schema):
            if "Noor" in user_prompt:
                raise ValueError("model returned nonsense")
            return good(system_prompt, user_prompt, schema)
        summary, reports = self.run_workflow(standard_inbox(), llm=flaky)
        self.assertEqual(summary.ai["analysed"], 1)
        self.assertEqual(summary.ai["failed"], 1)
        self.assertEqual(len(reports["python-developer"]["qualified"]), 1)
        self.assertEqual(len(reports["data-analyst"]["needs_review"]), 1)

    def test_matching_crash_becomes_manual_review(self):
        def crashing_match(job, record, embedder=None):
            if "noor" in record["candidate"]["email_from_email"]:
                raise RuntimeError("embedding model not available")
            return fake_match(job, record, embedder)
        summary, reports = self.run_workflow(standard_inbox(), match_fn=crashing_match)
        reviewed = reports["data-analyst"]["needs_review"][0]
        self.assertIn("manual review", reviewed["explanation"])
        self.assertEqual(len(reports["python-developer"]["qualified"]), 1)
        self.assertTrue(any(i["stage"] == "matching" for i in summary.issues))

    def test_missing_jobs_stop_cleanly_with_a_message(self):
        for name in os.listdir(self.paths.job_dir):
            os.remove(os.path.join(self.paths.job_dir, name))
        summary, reports = self.run_workflow(standard_inbox())
        self.assertEqual(reports, {})
        self.assertEqual(summary.issues[0]["stage"], "jobs")

    def test_broken_record_file_is_skipped(self):
        self.run_workflow(standard_inbox())
        with open(os.path.join(self.paths.records_dir, "zz_broken.json"), "w") as f:
            f.write("{not json")
        summary, reports = self.run_workflow(None, use_gmail=False)
        self.assertEqual(summary.stored_cvs, 2)


class JobLinkingTests(unittest.TestCase):
    jobs = [dict(PYTHON_JOB), dict(ANALYST_JOB)]

    def test_subject_names_the_job(self):
        job, reason = job_for_email("Application: Data Analyst", "", self.jobs)
        self.assertEqual(job["job_id"], "data-analyst")
        self.assertIn("subject", reason)

    def test_keyword_in_body(self):
        job, _ = job_for_email("My application", "I am a Python engineer.", self.jobs)
        self.assertEqual(job["job_id"], "python-developer")

    def test_unclear_email_is_left_for_hr(self):
        job, reason = job_for_email("Application", "Please see my CV", self.jobs)
        self.assertIsNone(job)
        self.assertIn("HR", reason)

    def test_two_jobs_in_the_subject_is_left_for_hr(self):
        job, _ = job_for_email("Python Developer or Data Analyst", "", self.jobs)
        self.assertIsNone(job)

    def test_single_open_job_takes_every_application(self):
        job, reason = job_for_email("Application", "", [self.jobs[0]])
        self.assertEqual(job["job_id"], "python-developer")
        self.assertEqual(reason, "Only one job is open")


class UnassignedCvTests(WorkflowTestCase):
    def test_cv_without_a_clear_job_is_listed_for_hr(self):
        inbox = FakeGmail(
            [gmail_message("m1", "Rami <rami@example.com>", "Job application",
                           "Please consider me.", [("rami.docx", DOCX_MIME, "a1")])],
            {"a1": cv_bytes("Rami", "Python")})
        summary, reports = self.run_workflow(inbox)
        self.assertEqual(summary.cvs_saved, 1)
        self.assertEqual(len(summary.unassigned_cvs), 1)
        self.assertEqual(summary.unassigned_cvs[0]["sender"], "rami@example.com")
        self.assertTrue(all(r["total_candidates"] == 0 for r in reports.values()))


class LoadJobsTests(WorkflowTestCase):
    def test_broken_job_file_is_skipped(self):
        with open(os.path.join(self.paths.job_dir, "broken.json"), "w") as f:
            f.write("{")
        self.assertEqual({j["job_id"] for j in load_jobs(self.paths.job_dir)},
                         {"python-developer", "data-analyst"})

    def test_job_id_defaults_to_file_name(self):
        job = {k: v for k, v in ANALYST_JOB.items() if k != "job_id"}
        with open(os.path.join(self.paths.job_dir, "Sales Manager.json"), "w") as f:
            json.dump(dict(job, job_title="Sales Manager"), f)
        ids = {j["job_id"] for j in load_jobs(self.paths.job_dir)}
        self.assertIn("sales-manager", ids)

    def test_the_project_job_file_is_valid(self):
        project_jobs = load_jobs(os.path.join(os.path.dirname(__file__), "..", "job"))
        self.assertEqual(project_jobs[0]["job_id"], "python-developer")


if __name__ == "__main__":
    unittest.main()
