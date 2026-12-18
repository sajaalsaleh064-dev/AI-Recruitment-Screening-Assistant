"""Step 13 / 15 - Tests for the FastAPI backend (src/api.py).

The API is tested with FastAPI's TestClient. Gmail, Ollama and the matcher are
replaced with the fakes from test_pipeline, and every file goes to a temporary
folder, so the tests run offline and never touch the real data/ folder.

Run:  python -m unittest tests.test_api -v
"""
import logging
import os
import unittest

from fastapi.testclient import TestClient

from src.matching import MEETS
from src.api import ApiSettings, create_app, slugify
from src.ollama_client import OllamaError
from tests.test_pipeline import (FakeGmail, WorkflowTestCase, fake_llm, fake_match,
                                 ollama_down, ollama_ok, standard_inbox)

JOB_TEXT = ("We are hiring a Backend Engineer in Amman. Required: Python and SQL. "
            "Docker is a plus. At least 2 years of experience as a developer.")


def job_llm(system_prompt, user_prompt, schema):
    """A fake Ollama answer for a job description."""
    return {"job_title": "Backend Engineer",
            "required_skills": [{"requirement": "Python", "must_have": True, "min_years": None},
                                {"requirement": "SQL", "must_have": True, "min_years": None},
                                {"requirement": "Docker", "must_have": False, "min_years": None},
                                {"requirement": "Kubernetes", "must_have": True,
                                 "min_years": None}],   # not in the text
            "required_experience": [], "education": [], "languages": [],
            "certifications": []}


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


class ApiTestCase(WorkflowTestCase):
    """A temporary project (two jobs) with an API client on top of it."""

    def make_client(self, inbox=None, llm=None, check_llm=ollama_ok):
        inbox = inbox if inbox is not None else standard_inbox()
        self.settings = ApiSettings(paths=self.paths, llm=llm or fake_llm(),
                                    check_llm=check_llm, gmail_service=lambda: inbox,
                                    match_fn=fake_match)
        return TestClient(create_app(self.settings))

    def setUp(self):
        super().setUp()
        self.client = self.make_client()

    def screen(self, **body):
        response = self.client.post("/screening", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def candidates(self, job_id="python-developer", **params):
        response = self.client.get(f"/jobs/{job_id}/candidates", params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
class JobEndpointTests(ApiTestCase):
    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.json(), {"status": "ok", "jobs": 2})

    def test_list_jobs(self):
        jobs = self.client.get("/jobs").json()
        self.assertEqual({j["job_id"] for j in jobs}, {"python-developer", "data-analyst"})
        python = next(j for j in jobs if j["job_id"] == "python-developer")
        self.assertEqual(python["must_have_ids"], ["R1"])
        self.assertEqual(python["preferred_ids"], ["R2"])

    def test_get_one_job_and_unknown_job(self):
        self.assertEqual(self.client.get("/jobs/data-analyst").json()["job_title"],
                         "Data Analyst")
        response = self.client.get("/jobs/no-such-job")
        self.assertEqual(response.status_code, 404)
        self.assertIn("no-such-job", response.json()["detail"])

    def test_create_job_with_ai_extraction(self):
        client = self.make_client(llm=job_llm)
        response = client.post("/jobs", json={"job_title": "Backend Engineer",
                                              "description": JOB_TEXT,
                                              "keywords": ["backend engineer", " "]})
        self.assertEqual(response.status_code, 201, response.text)
        job = response.json()
        self.assertEqual(job["job_id"], "backend-engineer")
        self.assertEqual([r["requirement"] for r in job["requirements"]],
                         ["Python", "SQL", "Docker"])
        self.assertEqual(job["must_have_ids"], ["R1", "R2"])
        self.assertEqual(job["keywords"], ["backend engineer"])
        # What the AI invented is not used, but shown to HR.
        self.assertEqual(job["unverified"][0]["value"], "Kubernetes")
        # Saved: the job is now open and used for screening.
        self.assertTrue(os.path.exists(os.path.join(self.paths.job_dir,
                                                    "backend-engineer.json")))
        self.assertTrue(os.path.exists(os.path.join(self.paths.job_dir,
                                                    "backend-engineer.txt")))
        self.assertEqual(client.get("/health").json()["jobs"], 3)

    def test_create_job_with_own_requirements_skips_the_ai(self):
        def no_llm(*args):
            raise AssertionError("the AI must not be called")
        client = self.make_client(llm=no_llm, check_llm=ollama_down)
        response = client.post("/jobs", json={
            "job_title": "QA Tester", "job_id": "qa-tester", "description": JOB_TEXT,
            "requirements": [{"category": "skill", "requirement": "Selenium"},
                             {"category": "experience", "requirement": "Testing",
                              "must_have": False, "min_years": 1}]})
        self.assertEqual(response.status_code, 201, response.text)
        job = response.json()
        self.assertEqual([r["id"] for r in job["requirements"]], ["R1", "R2"])
        self.assertEqual(job["requirements"][1]["min_years"], 1)
        self.assertEqual(job["must_have_ids"], ["R1"])

    def test_create_job_when_ollama_is_down(self):
        client = self.make_client(llm=job_llm, check_llm=ollama_down)
        response = client.post("/jobs", json={"job_title": "Backend Engineer",
                                              "description": JOB_TEXT})
        self.assertEqual(response.status_code, 503)
        self.assertIn("AI model", response.json()["detail"])
        self.assertFalse(os.path.exists(os.path.join(self.paths.job_dir,
                                                     "backend-engineer.json")))

    def test_create_job_when_the_ai_fails_midway(self):
        def broken_llm(*args):
            raise OllamaError("The model answered with invalid JSON")
        client = self.make_client(llm=broken_llm)
        response = client.post("/jobs", json={"job_title": "Backend Engineer",
                                              "description": JOB_TEXT})
        self.assertEqual(response.status_code, 503)

    def test_create_job_when_the_ai_finds_nothing(self):
        def empty_llm(*args):
            return {"job_title": None, "required_skills": [], "required_experience": [],
                    "education": [], "languages": [], "certifications": []}
        client = self.make_client(llm=empty_llm)
        response = client.post("/jobs", json={"job_title": "Backend Engineer",
                                              "description": JOB_TEXT})
        self.assertEqual(response.status_code, 422)
        self.assertIn("no requirements", response.json()["detail"])

    def test_invalid_job_information_is_rejected(self):
        bad_bodies = [
            {},                                                     # nothing
            {"job_title": "Dev"},                                   # no description
            {"job_title": "Dev", "description": "too short"},       # description too short
            {"job_title": "   ", "description": JOB_TEXT},          # blank title
            {"job_title": "Dev", "description": JOB_TEXT, "job_id": "Bad Id!"},
            {"job_title": "Dev", "description": JOB_TEXT,
             "requirements": [{"category": "hobby", "requirement": "Chess"}]},
            {"job_title": "Dev", "description": JOB_TEXT,
             "requirements": [{"category": "skill", "requirement": ""}]},
            {"job_title": "Dev", "description": JOB_TEXT,
             "requirements": [{"category": "experience", "requirement": "Python",
                               "min_years": -2}]},
        ]
        for body in bad_bodies:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/jobs", json=body).status_code, 422)

    def test_duplicate_job_id_is_refused(self):
        response = self.client.post("/jobs", json={
            "job_title": "Python Developer", "description": JOB_TEXT,
            "requirements": [{"category": "skill", "requirement": "Python"}]})
        self.assertEqual(response.status_code, 409)

    def test_hr_chooses_the_must_haves(self):
        response = self.client.put("/jobs/python-developer/must-haves",
                                   json={"must_have_ids": ["R2"]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["must_have_ids"], ["R2"])
        # Saved to the file: a new request reads the change back.
        self.assertEqual(self.client.get("/jobs/python-developer").json()["must_have_ids"],
                         ["R2"])

    def test_must_haves_with_unknown_id_change_nothing(self):
        response = self.client.put("/jobs/python-developer/must-haves",
                                   json={"must_have_ids": ["R2", "R99"]})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/jobs/python-developer").json()["must_have_ids"],
                         ["R1"])
        self.assertEqual(self.client.put("/jobs/nope/must-haves",
                                         json={"must_have_ids": []}).status_code, 404)

    def test_slugify(self):
        self.assertEqual(slugify("Senior Python / Django Developer!"),
                         "senior-python-django-developer")
        self.assertEqual(slugify("مطور"), "job")


# ---------------------------------------------------------------------------
# Screening and candidates
# ---------------------------------------------------------------------------
class ScreeningEndpointTests(ApiTestCase):
    def test_no_results_before_the_first_run(self):
        self.assertEqual(self.client.get("/screening/last").status_code, 404)
        self.assertEqual(self.candidates(), [])
        self.assertEqual(self.client.get("/jobs/python-developer/statistics").json()["total"],
                         0)

    def test_screening_requires_a_job(self):
        for name in os.listdir(self.paths.job_dir):
            os.remove(os.path.join(self.paths.job_dir, name))
        response = self.client.post("/screening", json={})
        self.assertEqual(response.status_code, 422)

    def test_invalid_screening_options(self):
        for body in ({"max_emails": 0}, {"max_emails": "many"}, {"shortlist_size": -1}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/screening", json=body).status_code, 422)

    def test_screening_from_gmail(self):
        summary = self.screen(max_emails=10)
        self.assertEqual(summary["gmail"]["status"], "ok")
        self.assertEqual(summary["cvs_saved"], 2)
        self.assertEqual(summary["files_skipped"], 2)        # broken PDF + photo
        self.assertEqual(self.client.get("/screening/last").json()["cvs_saved"], 2)

        python = self.candidates()
        self.assertEqual([c["name"] for c in python], ["Sara Ali"])
        self.assertEqual(python[0]["group"], "Meets all Must-Have requirements")
        self.assertEqual(python[0]["hr_decision"], "pending")
        self.assertEqual([c["name"] for c in self.candidates("data-analyst")], ["Noor"])

        stats = self.client.get("/jobs/python-developer/statistics").json()
        self.assertEqual(stats["total"], 1)
        self.assertEqual(self.client.get("/jobs").json()[0]["candidates"]
                         + self.client.get("/jobs").json()[1]["candidates"], 2)

    def test_offline_screening_does_not_use_gmail(self):
        def gmail_must_not_be_used():
            raise AssertionError("Gmail must not be used")
        self.settings.gmail_service = gmail_must_not_be_used
        summary = self.screen(use_gmail=False)
        self.assertEqual(summary["cvs_saved"], 0)

    def test_gmail_failure_is_reported_not_crashed(self):
        import httplib2
        from googleapiclient.errors import HttpError
        error = HttpError(httplib2.Response({"status": 500}), b"server error")
        client = self.make_client(inbox=FakeGmail([], {}, list_error=error))
        response = client.post("/screening", json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotEqual(response.json()["gmail"]["status"], "ok")

    def test_unexpected_failure_returns_500(self):
        def broken_inbox():
            raise RuntimeError("token.json is damaged")
        self.settings.gmail_service = broken_inbox
        response = self.client.post("/screening", json={})
        self.assertEqual(response.status_code, 500)
        self.assertIn("token.json is damaged", response.json()["detail"])

    def test_screening_when_ollama_is_down_keeps_the_cvs(self):
        client = self.make_client(check_llm=ollama_down)
        summary = client.post("/screening", json={}).json()
        self.assertEqual(summary["ai"]["status"], "skipped")
        self.assertEqual(summary["cvs_saved"], 2)
        # Candidates are still listed, for HR to review by hand.
        self.assertEqual(len(self.candidates()), 1)
        self.assertEqual(self.candidates()[0]["group"], "Needs further review")

    def test_candidate_filters(self):
        self.screen()
        self.assertEqual(len(self.candidates(group="qualified")), 1)
        self.assertEqual(self.candidates(group="not_qualified"), [])
        self.assertEqual(len(self.candidates(shortlisted="true")), 1)
        self.assertEqual(self.client.get("/jobs/python-developer/candidates",
                                         params={"group": "best"}).status_code, 422)
        self.assertEqual(self.client.get("/jobs/nope/candidates").status_code, 404)
        self.assertEqual(self.client.get("/jobs/nope/statistics").status_code, 404)

    def test_candidate_details_and_evidence(self):
        self.screen()
        candidate_id = self.candidates()[0]["id"]
        details = self.client.get(f"/candidates/{candidate_id}").json()
        self.assertEqual(details["email"], "sara@example.com")
        self.assertEqual([r["requirement_id"] for r in details["results"]], ["R1", "R2"])
        self.assertEqual({r["status"] for r in details["results"]}, {MEETS})
        self.assertIn("evidence", details["results"][0])
        self.assertIn("skills", details["cv_info"])
        self.assertEqual(self.client.get("/candidates/9999").status_code, 404)
        self.assertEqual(self.client.get("/candidates/abc").status_code, 422)

    def test_original_cv_is_downloadable(self):
        self.screen()
        candidate_id = self.candidates()[0]["id"]
        response = self.client.get(f"/candidates/{candidate_id}/cv")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"PK"))   # a .docx is a zip file
        self.assertIn("Sara_CV.docx", response.headers["content-disposition"])

    def test_missing_cv_file_gives_404(self):
        self.screen()
        candidate = self.client.get(f"/candidates/{self.candidates()[0]['id']}").json()
        os.remove(candidate["cv_file"])
        response = self.client.get(f"/candidates/{candidate['id']}/cv")
        self.assertEqual(response.status_code, 404)
        self.assertIn("no longer exists", response.json()["detail"])

    def test_hr_decision(self):
        self.screen()
        candidate_id = self.candidates()[0]["id"]
        response = self.client.put(f"/candidates/{candidate_id}/decision",
                                   json={"decision": "shortlist", "note": "Strong Python"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["hr_decision"], "shortlist")
        self.assertEqual(response.json()["hr_note"], "Strong Python")
        stats = self.client.get("/jobs/python-developer/statistics").json()
        self.assertEqual(stats["hr_decisions"], {"shortlist": 1})

    def test_invalid_hr_decision(self):
        self.screen()
        candidate_id = self.candidates()[0]["id"]
        self.assertEqual(self.client.put(f"/candidates/{candidate_id}/decision",
                                         json={"decision": "hire"}).status_code, 422)
        self.assertEqual(self.client.put(f"/candidates/{candidate_id}/decision",
                                         json={}).status_code, 422)
        self.assertEqual(self.client.put("/candidates/9999/decision",
                                         json={"decision": "reject"}).status_code, 404)


# ---------------------------------------------------------------------------
# Stage 15: the whole workflow, the way HR uses it through the interface
# ---------------------------------------------------------------------------
class FullWorkflowTest(ApiTestCase):
    jobs = ()   # HR starts with an empty project

    def test_from_job_description_to_hr_decision(self):
        cv_llm = fake_llm()

        def llm(system_prompt, user_prompt, schema):
            if "required_skills" in schema["properties"]:
                return job_llm(system_prompt, user_prompt, schema)
            return cv_llm(system_prompt, user_prompt, schema)

        client = self.make_client(llm=llm)
        self.assertEqual(client.post("/screening", json={}).status_code, 422)  # no job yet

        # 1. HR creates a job; the AI extracts the requirements.
        created = client.post("/jobs", json={"job_title": "Backend Engineer",
                                             "description": JOB_TEXT}).json()
        self.assertEqual(created["must_have_ids"], ["R1", "R2"])     # Python, SQL

        # 2. HR reviews the requirements: only Python is a Must-Have.
        reviewed = client.put("/jobs/backend-engineer/must-haves",
                              json={"must_have_ids": ["R1"]}).json()
        self.assertEqual(reviewed["preferred_ids"], ["R2", "R3"])

        # 3. HR starts the screening: Gmail -> CVs -> text -> AI -> matching -> DB.
        summary = client.post("/screening", json={"max_emails": 20}).json()
        self.assertEqual(summary["cvs_saved"], 2)
        self.assertEqual(summary["ai"]["analysed"], 2)
        self.assertIn("backend-engineer", summary["reports"])

        # 4. HR sees the statistics and the ranked candidates.
        stats = client.get("/jobs/backend-engineer/statistics").json()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["hr_decisions"], {"pending": 2})
        ranked = client.get("/jobs/backend-engineer/candidates").json()
        self.assertEqual([c["name"] for c in ranked], ["Sara Ali", "Noor"])
        self.assertEqual(ranked[0]["group"], "Meets all Must-Have requirements")
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertEqual(ranked[1]["group"],
                         "Does not meet one or more Must-Have requirements")
        self.assertEqual(ranked[1]["failed_must_haves"], ["R1"])

        # 5. HR opens a candidate, checks the evidence and the CV, and decides.
        details = client.get(f"/candidates/{ranked[1]['id']}").json()
        missing = [r["requirement"] for r in details["results"]
                   if r["must_have"] and r["status"] != MEETS]
        self.assertEqual(missing, ["Python"])
        self.assertEqual(client.get(f"/candidates/{ranked[0]['id']}/cv").status_code, 200)
        client.put(f"/candidates/{ranked[0]['id']}/decision", json={"decision": "shortlist"})
        client.put(f"/candidates/{ranked[1]['id']}/decision", json={"decision": "reject"})

        # 6. A second run finds nothing new and keeps HR's decisions.
        again = client.post("/screening", json={}).json()
        self.assertEqual(again["cvs_saved"], 0)
        stats = client.get("/jobs/backend-engineer/statistics").json()
        self.assertEqual(stats["hr_decisions"], {"shortlist": 1, "reject": 1})


if __name__ == "__main__":
    unittest.main()
