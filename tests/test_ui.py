"""Step 14 / 15 - Smoke tests for the Streamlit interface.

A real API (uvicorn) runs in a background thread on a free port, on a
temporary project filled by a fake screening run (fake Gmail, fake AI).
Every Streamlit page is then run with streamlit.testing.AppTest and checked
for errors, so the whole path UI -> requests -> FastAPI -> SQLite is tested.

Run:  python -m unittest tests.test_ui -v
"""
import logging
import os
import socket
import sys
import threading
import time
import unittest

try:
    import uvicorn
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None

from src.api import ApiSettings, create_app
from tests.test_pipeline import (ANALYST_JOB, PYTHON_JOB, WorkflowTestCase, fake_llm,
                                 fake_match, ollama_ok, standard_inbox)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UI_DIR = os.path.join(ROOT, "ui")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipIf(AppTest is None, "streamlit / uvicorn are not installed")
class StreamlitPagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)
        # A temporary project with two jobs.
        cls.project = WorkflowTestCase("run")
        cls.project.jobs = (PYTHON_JOB, ANALYST_JOB)
        cls.project.setUp()
        inbox = standard_inbox()
        settings = ApiSettings(paths=cls.project.paths, llm=fake_llm(),
                               check_llm=ollama_ok, gmail_service=lambda: inbox,
                               match_fn=fake_match)
        port = free_port()
        cls.server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1",
                                                   port=port, log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(0.05)

        os.environ["API_URL"] = f"http://127.0.0.1:{port}"
        sys.path.insert(0, UI_DIR)
        for name in ("api_client", "common"):   # read API_URL again
            sys.modules.pop(name, None)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        cls.project.tearDown()
        sys.path.remove(UI_DIR)
        os.environ.pop("API_URL", None)
        logging.disable(logging.NOTSET)

    def run_page(self, page, state=None):
        app = AppTest.from_file(os.path.join(UI_DIR, page), default_timeout=60)
        for key, value in (state or {}).items():
            app.session_state[key] = value
        app.run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertFalse(app.error, [e.value for e in app.error])
        return app

    def test_1_home_runs_the_screening(self):
        app = self.run_page("Home.py")
        self.assertIn("No screening has been run yet.", [i.value for i in app.info])
        app.button[0].click().run()          # the form's "Start screening" button
        self.assertFalse(app.exception)
        self.assertIn("Screening finished.", [s.value for s in app.success])
        metrics = {m.label: m.value for m in app.metric}
        self.assertEqual(metrics["New CVs"], "2")
        self.assertEqual(metrics["Applications"], "1")

    def test_2_requirements_page_shows_the_must_haves(self):
        app = self.run_page("pages/2_Requirements.py", {"job_id": "python-developer"})
        self.assertIn("1 Must-Have · 1 Preferred", [c.value for c in app.caption])

    def test_3_create_job_validates_input(self):
        app = self.run_page("pages/1_Create_Job.py")
        app.text_input[0].input("QA")
        app.text_area[0].input("too short")
        app.button[0].click().run()
        self.assertTrue(app.error)          # a clear message, no request sent

    def test_4_create_job_with_the_ai(self):
        app = self.run_page("pages/1_Create_Job.py")
        app.text_input[0].input("Data Engineer")
        app.text_area[0].input("We need a Data Engineer with strong SQL and Python skills "
                               "to build data pipelines.")
        app.button[0].click().run()
        # The fake AI returns no job requirements, so the API refuses politely.
        self.assertIn("no requirements", " ".join(e.value for e in app.error))

    def test_5_candidates_and_details(self):
        app = AppTest.from_file(os.path.join(UI_DIR, "Home.py"), default_timeout=60)
        app.run()
        app.button[0].click().run()          # make sure the screening ran
        cands = self.run_page("pages/3_Candidates.py", {"job_id": "python-developer"})
        self.assertEqual(len(cands.dataframe), 1)
        self.assertEqual(cands.dataframe[0].value["name"].tolist(), ["Sara Ali"])

        details = self.run_page("pages/4_Candidate_Details.py",
                                {"job_id": "python-developer"})
        self.assertIn("Sara Ali", [h.value for h in details.subheader])
        self.assertIn("Meets every Must-Have requirement.",
                      [s.value for s in details.success])
        details.radio[0].set_value("shortlist")
        details.button[0].click().run()
        self.assertIn("Saved: ⭐ Shortlist", [s.value for s in details.success])


if __name__ == "__main__":
    unittest.main()
