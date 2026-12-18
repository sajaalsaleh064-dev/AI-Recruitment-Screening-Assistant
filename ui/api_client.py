"""Step 14 - A small client the Streamlit pages use to talk to the FastAPI backend.

All network calls go through this file, so the pages stay simple and every
error is turned into one readable message (ApiError).
"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 30            # seconds, normal requests
SCREENING_TIMEOUT = 3600  # a screening run reads Gmail and calls the AI for every CV


class ApiError(Exception):
    """The API could not be reached, or it answered with an error."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _detail(response):
    """The error message FastAPI sends back ('detail'), made readable."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text or response.reason
    if isinstance(detail, list):  # Pydantic validation errors
        return "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}"
                         for e in detail)
    return str(detail)


class ApiClient:
    def __init__(self, base_url=API_URL, session=None):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def _request(self, method, path, timeout=TIMEOUT, **kwargs):
        try:
            response = self.session.request(method, self.base_url + path,
                                            timeout=timeout, **kwargs)
        except requests.ConnectionError as e:
            raise ApiError(f"Cannot reach the API at {self.base_url}. Start it with: "
                           "uvicorn src.api:app --reload") from e
        except requests.Timeout as e:
            raise ApiError("The API took too long to answer.") from e
        if response.status_code >= 400:
            raise ApiError(_detail(response), response.status_code)
        return response

    # ----- jobs ---------------------------------------------------------------
    def health(self):
        return self._request("GET", "/health").json()

    def jobs(self):
        return self._request("GET", "/jobs").json()

    def job(self, job_id):
        return self._request("GET", f"/jobs/{job_id}").json()

    def create_job(self, job_title, description, keywords=(), job_id=None):
        body = {"job_title": job_title, "description": description,
                "keywords": list(keywords)}
        if job_id:
            body["job_id"] = job_id
        # The AI reads the description, which can take a while on a laptop.
        return self._request("POST", "/jobs", json=body, timeout=600).json()

    def set_must_haves(self, job_id, must_have_ids):
        return self._request("PUT", f"/jobs/{job_id}/must-haves",
                             json={"must_have_ids": list(must_have_ids)}).json()

    def candidates(self, job_id, group=None, shortlisted=False):
        params = {"shortlisted": str(bool(shortlisted)).lower()}
        if group:
            params["group"] = group
        return self._request("GET", f"/jobs/{job_id}/candidates", params=params).json()

    def statistics(self, job_id):
        return self._request("GET", f"/jobs/{job_id}/statistics").json()

    # ----- screening ----------------------------------------------------------
    def run_screening(self, use_gmail=True, max_emails=50, shortlist_size=20):
        body = {"use_gmail": use_gmail, "max_emails": max_emails,
                "shortlist_size": shortlist_size}
        return self._request("POST", "/screening", json=body,
                             timeout=SCREENING_TIMEOUT).json()

    def last_screening(self):
        try:
            return self._request("GET", "/screening/last").json()
        except ApiError as e:
            if e.status_code == 404:
                return None
            raise

    # ----- candidates ---------------------------------------------------------
    def candidate(self, candidate_id):
        return self._request("GET", f"/candidates/{candidate_id}").json()

    def candidate_cv(self, candidate_id):
        """The original CV file as bytes."""
        return self._request("GET", f"/candidates/{candidate_id}/cv").content

    def set_decision(self, candidate_id, decision, note=None):
        return self._request("PUT", f"/candidates/{candidate_id}/decision",
                             json={"decision": decision, "note": note or None}).json()
