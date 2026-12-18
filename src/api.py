"""Step 13 - Backend API (FastAPI).

The API connects the user interface to the Python functions built in the
earlier steps. Every endpoint validates its input with Pydantic and answers
with JSON.

Jobs
    GET    /jobs                          open jobs with candidate counts
    POST   /jobs                          create a job; the AI extracts the
                                          requirements from the description
    GET    /jobs/{job_id}                 one job and its requirements
    PUT    /jobs/{job_id}/must-haves      HR chooses the Must-Have requirements
    GET    /jobs/{job_id}/candidates      ranked candidates (filter by group)
    GET    /jobs/{job_id}/statistics      counts per group and HR decision
Screening
    POST   /screening                     run the workflow (Gmail -> ranking)
    GET    /screening/last                summary of the last run
Candidates
    GET    /candidates/{id}               details, results and evidence
    GET    /candidates/{id}/cv            the original CV file
    PUT    /candidates/{id}/decision      Shortlist / Review Later / Reject
Other
    GET    /health                        is the API running?

Run:   uvicorn src.api:app --reload
Docs:  http://127.0.0.1:8000/docs  (try every endpoint in the browser)
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, get_args

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import config
from src.ai_extraction import extract_job_requirements, job_from_extraction
from src.job_description import (CATEGORIES, JobDescriptionError, load_jobs, save_job,
                                 set_must_haves, validate_job)
from src.ollama_client import OllamaError, check_ollama, generate_json
from src.pipeline import WorkflowPaths, run_screening
from src.ranking import NEEDS_REVIEW, NOT_QUALIFIED, QUALIFIED
from src.storage import (HR_DECISIONS, StorageError, get_candidate, get_candidates,
                         list_jobs, set_hr_decision, statistics)

logger = logging.getLogger(__name__)

Category = Literal["skill", "experience", "education", "language", "certification"]
Decision = Literal["pending", "shortlist", "review_later", "reject"]
GroupName = Literal["qualified", "needs_review", "not_qualified"]
GROUPS = {"qualified": QUALIFIED, "needs_review": NEEDS_REVIEW,
          "not_qualified": NOT_QUALIFIED}


# ---------------------------------------------------------------------------
# Settings: what the API works on (tests replace these with fakes)
# ---------------------------------------------------------------------------
@dataclass
class ApiSettings:
    paths: WorkflowPaths = field(default_factory=WorkflowPaths)
    llm: Callable = generate_json
    check_llm: Callable = check_ollama
    gmail_service: Optional[Callable] = None   # returns a Gmail service; None = real login
    match_fn: Optional[Callable] = None        # None = real matching


# ---------------------------------------------------------------------------
# Pydantic models: incoming data and responses
# ---------------------------------------------------------------------------
class Requirement(BaseModel):
    id: str
    category: Category
    requirement: str = Field(min_length=1)
    must_have: bool
    min_years: Optional[float] = Field(default=None, ge=0)


class RequirementIn(BaseModel):
    category: Category
    requirement: str = Field(min_length=1, max_length=500)
    must_have: bool = True
    min_years: Optional[float] = Field(default=None, ge=0, le=60)


class JobCreate(BaseModel):
    job_title: str = Field(min_length=2, max_length=150)
    description: str = Field(min_length=30, max_length=20000,
                             description="The job advert as free text")
    job_id: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{1,60}$")
    keywords: List[str] = Field(default_factory=list,
                                description="Words that link an email to this job")
    requirements: Optional[List[RequirementIn]] = Field(
        default=None, description="Leave empty to let the AI extract them")

    @field_validator("job_title", "description")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class Job(BaseModel):
    job_id: str
    job_title: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    requirements: List[Requirement]
    must_have_ids: List[str]
    preferred_ids: List[str]
    candidates: int = 0
    unverified: List[dict] = Field(default_factory=list,
                                   description="AI findings not found in the text (unused)")


class MustHavesIn(BaseModel):
    must_have_ids: List[str] = Field(description="Ids of the Must-Have requirements")


class ScreeningRequest(BaseModel):
    use_gmail: bool = True
    max_emails: int = Field(default=config.MAX_EMAILS_PER_RUN, ge=1, le=500)
    shortlist_size: int = Field(default=config.SHORTLIST_SIZE, ge=0, le=1000)


class DecisionIn(BaseModel):
    decision: Decision
    note: Optional[str] = Field(default=None, max_length=1000)


class Candidate(BaseModel):
    """A candidate row; extra fields (results, cv_info...) are passed through."""
    model_config = ConfigDict(extra="allow")
    id: int
    job_id: str
    name: Optional[str] = None
    email: Optional[str] = None
    group: Optional[str] = None
    rank: Optional[int] = None
    shortlisted: bool = False
    score: Optional[float] = None
    preferred_score: Optional[float] = None
    hr_decision: str


class Health(BaseModel):
    status: str
    jobs: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]
    return slug or "job"


def _job_counts(settings):
    try:
        return {j["job_id"]: j["candidates"] for j in list_jobs(settings.paths.db_path)}
    except Exception as e:  # database missing or unreadable: counts are optional
        logger.warning("Could not read candidate counts: %s", e)
        return {}


def _job_out(job, counts=None, unverified=None):
    requirements = job["requirements"]
    return Job(job_id=job["job_id"], job_title=job.get("job_title"),
               keywords=job.get("keywords") or [], requirements=requirements,
               must_have_ids=[r["id"] for r in requirements if r["must_have"]],
               preferred_ids=[r["id"] for r in requirements if not r["must_have"]],
               candidates=(counts or {}).get(job["job_id"], 0),
               unverified=unverified or [])


def _open_jobs(settings):
    try:
        return load_jobs(settings.paths.job_dir)
    except JobDescriptionError:
        return []  # no job created yet


def _find_job(settings, job_id):
    for job in _open_jobs(settings):
        if job["job_id"] == job_id:
            return job
    raise HTTPException(status_code=404, detail=f"No open job with id '{job_id}'")


def _known_job(settings, job_id):
    """A job is known if it is open or still has stored candidates."""
    if any(j["job_id"] == job_id for j in _open_jobs(settings)):
        return
    if job_id in _job_counts(settings):
        return
    raise HTTPException(status_code=404, detail=f"No job with id '{job_id}'")


def _candidate_or_404(settings, candidate_id):
    try:
        return get_candidate(candidate_id, settings.paths.db_path)
    except StorageError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


# ---------------------------------------------------------------------------
# The application
# ---------------------------------------------------------------------------
def create_app(settings=None):
    settings = settings or ApiSettings()
    app = FastAPI(
        title="AI Recruitment Screening Assistant",
        description="Screens CVs from Gmail against job requirements. The results "
                    "are recommendations for HR, never hiring decisions.",
        version="1.0.0")
    app.state.settings = settings

    @app.get("/health", response_model=Health, tags=["other"])
    def health():
        return Health(status="ok", jobs=len(_open_jobs(settings)))

    # ----- jobs -------------------------------------------------------------
    @app.get("/jobs", response_model=List[Job], tags=["jobs"])
    def get_jobs():
        counts = _job_counts(settings)
        return [_job_out(job, counts) for job in _open_jobs(settings)]

    @app.post("/jobs", response_model=Job, status_code=201, tags=["jobs"])
    def create_job(data: JobCreate):
        job_id = data.job_id or slugify(data.job_title)
        if any(j["job_id"] == job_id for j in _open_jobs(settings)):
            raise HTTPException(status_code=409, detail=f"A job with id '{job_id}' exists")

        unverified = []
        if data.requirements:
            requirements = [dict(r.model_dump(exclude_none=True), id=f"R{i}")
                            for i, r in enumerate(data.requirements, start=1)]
        else:
            try:
                settings.check_llm()
                extracted = extract_job_requirements(data.description, llm=settings.llm)
            except OllamaError as e:
                raise HTTPException(status_code=503,
                                    detail=f"The AI model is not available: {e}") from e
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
            requirements = job_from_extraction(extracted)["requirements"]
            unverified = extracted["unverified"]
            if not requirements:
                raise HTTPException(
                    status_code=422,
                    detail="The AI found no requirements in this description. "
                           "Add more detail or send the requirements yourself.")

        job = {"job_id": job_id, "job_title": data.job_title,
               "keywords": [k.strip() for k in data.keywords if k.strip()],
               "requirements": requirements}
        try:
            validate_job(job)
            os.makedirs(settings.paths.job_dir, exist_ok=True)
            save_job(job, os.path.join(settings.paths.job_dir, f"{job_id}.json"))
            with open(os.path.join(settings.paths.job_dir, f"{job_id}.txt"), "w",
                      encoding="utf-8") as f:
                f.write(data.description + "\n")
        except JobDescriptionError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        return _job_out(job, unverified=unverified)

    @app.get("/jobs/{job_id}", response_model=Job, tags=["jobs"])
    def get_job(job_id: str):
        return _job_out(_find_job(settings, job_id), _job_counts(settings))

    @app.put("/jobs/{job_id}/must-haves", response_model=Job, tags=["jobs"])
    def update_must_haves(job_id: str, data: MustHavesIn):
        job = _find_job(settings, job_id)
        try:
            set_must_haves(job, data.must_have_ids)
            save_job(job, job["source_file"])
        except JobDescriptionError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        return _job_out(job, _job_counts(settings))

    @app.get("/jobs/{job_id}/candidates", response_model=List[Candidate], tags=["jobs"])
    def job_candidates(job_id: str,
                       group: Optional[GroupName] = Query(default=None),
                       shortlisted: bool = False):
        _known_job(settings, job_id)
        return get_candidates(job_id, GROUPS.get(group), shortlisted,
                              settings.paths.db_path)

    @app.get("/jobs/{job_id}/statistics", tags=["jobs"])
    def job_statistics(job_id: str):
        _known_job(settings, job_id)
        return statistics(job_id, settings.paths.db_path)

    # ----- screening ----------------------------------------------------------
    @app.post("/screening", tags=["screening"])
    def start_screening(data: ScreeningRequest = ScreeningRequest()):
        if not _open_jobs(settings):
            raise HTTPException(status_code=422,
                                detail="There is no valid job yet. Create a job first.")
        try:
            service = settings.gmail_service() if (data.use_gmail and
                                                   settings.gmail_service) else None
            summary, _ = run_screening(
                use_gmail=data.use_gmail, max_emails=data.max_emails, service=service,
                llm=settings.llm, check_llm=settings.check_llm,
                match_fn=settings.match_fn, paths=settings.paths,
                shortlist_size=data.shortlist_size)
        except Exception as e:  # unexpected: report it, keep the API running
            logger.exception("Screening failed")
            raise HTTPException(status_code=500, detail=f"Screening failed: {e}") from e
        return summary.to_dict()

    @app.get("/screening/last", tags=["screening"])
    def last_screening():
        path = settings.paths.summary_path
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="No screening has been run yet")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    # ----- candidates ---------------------------------------------------------
    @app.get("/candidates/{candidate_id}", response_model=Candidate, tags=["candidates"])
    def candidate_details(candidate_id: int):
        return _candidate_or_404(settings, candidate_id)

    @app.get("/candidates/{candidate_id}/cv", tags=["candidates"])
    def candidate_cv(candidate_id: int):
        candidate = _candidate_or_404(settings, candidate_id)
        path = candidate.get("cv_file") or ""
        # Only files inside the CV folder are ever sent.
        cv_dir = os.path.realpath(settings.paths.cv_dir)
        real = os.path.realpath(path)
        if not path or os.path.commonpath([cv_dir, real]) != cv_dir:
            raise HTTPException(status_code=404, detail="The CV file is not available")
        if not os.path.isfile(real):
            raise HTTPException(status_code=404, detail="The CV file no longer exists")
        return FileResponse(real, filename=candidate.get("original_filename")
                            or os.path.basename(real))

    @app.put("/candidates/{candidate_id}/decision", response_model=Candidate,
             tags=["candidates"])
    def candidate_decision(candidate_id: int, data: DecisionIn):
        try:
            set_hr_decision(candidate_id, data.decision, data.note, settings.paths.db_path)
        except StorageError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return _candidate_or_404(settings, candidate_id)

    return app


app = create_app()

# The API's choices must stay in step with the rest of the project.
assert get_args(Category) == tuple(CATEGORIES)
assert get_args(Decision) == tuple(HR_DECISIONS)
