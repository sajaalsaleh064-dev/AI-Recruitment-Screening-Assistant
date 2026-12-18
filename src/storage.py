"""Step 12 - Organise and save the results in one SQLite database.

The JSON and CSV reports are good for reading. The user interface needs
something it can query and update, so every screening run is also stored
in a small SQLite database (one file, no server, part of Python):

    jobs            one row per job: title, Must-Have / Preferred requirements
    candidates      one row per candidate per job: contact details, the
                    original CV file, extracted information, group, rank,
                    scores, and HR's own decision
    match_results   one row per candidate per requirement: status,
                    explanation, evidence lines from the CV

No duplicates: a candidate is identified by the job plus the sender's email
address (or, without an email, the CV's fingerprint). Processing the same
application again, or a new CV from the same person for the same job,
UPDATES that candidate instead of adding a second one.

HR's decision (Shortlist / Review Later / Reject) is never overwritten when
the candidates are screened again.

Show what is stored:  python -m src.storage
"""
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

from src.config import DB_PATH

logger = logging.getLogger(__name__)

# HR's own decision per candidate (set in the user interface).
HR_PENDING = "pending"
HR_DECISIONS = (HR_PENDING, "shortlist", "review_later", "reject")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    job_title       TEXT,
    requirements    TEXT NOT NULL,          -- JSON list, as in the job file
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id              TEXT NOT NULL REFERENCES jobs(job_id),
    candidate_key       TEXT NOT NULL,      -- email or CV fingerprint
    name                TEXT,
    email               TEXT,
    phones              TEXT,               -- JSON list from the CV
    message_id          TEXT,               -- Gmail message of the application
    email_subject       TEXT,
    cv_file             TEXT,               -- the original CV file on disk
    original_filename   TEXT,               -- file name as the candidate sent it
    cv_sha256           TEXT,
    record_file         TEXT,               -- extracted text + AI information (JSON)
    extraction_status   TEXT,
    cv_info             TEXT,               -- JSON from the AI extraction
    grp                 TEXT,               -- qualified / needs review / not qualified
    rank                INTEGER,
    shortlisted         INTEGER NOT NULL DEFAULT 0,
    score               REAL,
    preferred_score     REAL,
    must_haves_met      TEXT,
    preferred_met       TEXT,
    failed_must_haves   TEXT,               -- JSON list of requirement ids
    partial_must_haves  TEXT,               -- JSON list of requirement ids
    explanation         TEXT,
    hr_decision         TEXT NOT NULL DEFAULT 'pending',
    hr_note             TEXT,
    hr_updated_at       TEXT,
    first_seen_at       TEXT NOT NULL,
    screened_at         TEXT,
    UNIQUE (job_id, candidate_key)
);

CREATE TABLE IF NOT EXISTS match_results (
    candidate_id    INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    requirement_id  TEXT NOT NULL,
    requirement     TEXT,
    category        TEXT,
    must_have       INTEGER NOT NULL,
    status          TEXT NOT NULL,
    explanation     TEXT,
    evidence        TEXT,                   -- JSON list of CV lines
    similarity      REAL,
    method          TEXT,
    needs_manual_check INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (candidate_id, requirement_id)
);
"""


class StorageError(Exception):
    """Raised for invalid input, such as an unknown candidate or decision."""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(value):
    return json.dumps(value, ensure_ascii=False)


def _loads(text, default=None):
    if text in (None, ""):
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


@contextmanager
def connect(path=DB_PATH):
    """Open the database (created on first use); commit when done."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Identity: one candidate per job
# ---------------------------------------------------------------------------
def candidate_key(record):
    """What makes two applications the same candidate for one job."""
    email = (record.get("candidate", {}).get("email_from_email") or "").strip().lower()
    if email:
        return f"email:{email}"
    if record.get("cv_sha256"):
        return f"cv:{record['cv_sha256']}"
    return f"file:{record.get('cv_file')}"


def latest_per_candidate(records):
    """Keep only the newest CV of every candidate per job.

    Returns (kept, superseded). A candidate who applies twice for the same
    job (for example with an updated CV) is screened once, on the newest CV.
    """
    newest = {}
    for record in records:
        key = (record.get("job_id"), candidate_key(record))
        current = newest.get(key)
        if current is None or (record.get("extracted_at") or "") >= (
                current.get("extracted_at") or ""):
            newest[key] = record
    kept = list(newest.values())
    kept_ids = {id(r) for r in kept}
    superseded = [r for r in records if id(r) not in kept_ids]
    return kept, superseded


# ---------------------------------------------------------------------------
# 2. Saving
# ---------------------------------------------------------------------------
def save_job(conn, job):
    conn.execute(
        """INSERT INTO jobs (job_id, job_title, requirements, updated_at)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(job_id) DO UPDATE SET job_title = excluded.job_title,
               requirements = excluded.requirements, updated_at = excluded.updated_at""",
        (job["job_id"], job.get("job_title"), _dumps(job["requirements"]), _now()))


def _upsert_candidate(conn, job_id, record, ranked):
    """Insert or update one candidate. Keeps the id and HR's decision."""
    info = record.get("cv_info") or {}
    contact = record.get("candidate", {})
    must, pref = ranked.get("must_haves") or {}, ranked.get("preferred") or {}
    values = {
        "job_id": job_id,
        "candidate_key": candidate_key(record),
        "name": ranked["candidate"].get("name") or info.get("name")
                or contact.get("name_from_email"),
        "email": contact.get("email_from_email"),
        "phones": _dumps(contact.get("phones_in_cv") or []),
        "message_id": record.get("message_id"),
        "email_subject": record.get("email_subject"),
        "cv_file": record.get("cv_file"),
        "original_filename": record.get("original_filename"),
        "cv_sha256": record.get("cv_sha256"),
        "record_file": record.get("record_file"),
        "extraction_status": (record.get("extraction") or {}).get("status"),
        "cv_info": _dumps(info) if info else None,
        "grp": ranked["group"],
        "rank": ranked.get("rank"),
        "shortlisted": int(bool(ranked.get("shortlisted"))),
        "score": ranked.get("score"),
        "preferred_score": ranked.get("preferred_score"),
        "must_haves_met": f"{must.get('met', 0)}/{must.get('total', 0)}",
        "preferred_met": f"{pref.get('met', 0)}/{pref.get('total', 0)}",
        "failed_must_haves": _dumps(ranked.get("failed_must_haves") or []),
        "partial_must_haves": _dumps(ranked.get("partial_must_haves") or []),
        "explanation": ranked.get("explanation"),
        "first_seen_at": _now(),
        "screened_at": _now(),
    }
    columns = ", ".join(values)
    marks = ", ".join(f":{c}" for c in values)
    updates = ", ".join(f"{c} = excluded.{c}" for c in values
                        if c not in ("job_id", "candidate_key", "first_seen_at"))
    conn.execute(f"""INSERT INTO candidates ({columns}) VALUES ({marks})
                     ON CONFLICT(job_id, candidate_key) DO UPDATE SET {updates}""", values)
    row = conn.execute("SELECT id FROM candidates WHERE job_id = ? AND candidate_key = ?",
                       (job_id, values["candidate_key"])).fetchone()
    return row["id"]


def _replace_results(conn, candidate_id, results):
    conn.execute("DELETE FROM match_results WHERE candidate_id = ?", (candidate_id,))
    conn.executemany(
        """INSERT INTO match_results (candidate_id, requirement_id, requirement, category,
               must_have, status, explanation, evidence, similarity, method,
               needs_manual_check)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [(candidate_id, r["requirement_id"], r.get("requirement"), r.get("category"),
          int(bool(r["must_have"])), r["status"], r.get("explanation"),
          _dumps(r.get("evidence") or []), r.get("similarity"), r.get("method"),
          int(bool(r.get("needs_manual_check")))) for r in results])


def save_screening(job, records, report, path=DB_PATH):
    """Store the job, its candidates and their results from one screening.

    `records` are the CV records that were screened for this job; they are
    matched to the report's candidates through their CV file.
    Returns the number of candidates stored.
    """
    by_file = {r.get("cv_file"): r for r in records}
    stored = 0
    with connect(path) as conn:
        save_job(conn, job)
        for group in ("qualified", "needs_review", "not_qualified"):
            for ranked in report[group]:
                record = by_file.get(ranked["candidate"].get("cv_file"))
                if record is None:
                    logger.warning("No CV record for %s; not stored",
                                   ranked["candidate"].get("name"))
                    continue
                candidate_id = _upsert_candidate(conn, job["job_id"], record, ranked)
                _replace_results(conn, candidate_id, ranked.get("results") or [])
                stored += 1
    return stored


# ---------------------------------------------------------------------------
# 3. Reading (for the API and the user interface)
# ---------------------------------------------------------------------------
def _candidate_dict(row):
    data = dict(row)
    data["group"] = data.pop("grp")
    data["shortlisted"] = bool(data["shortlisted"])
    for field, default in (("phones", []), ("failed_must_haves", []),
                           ("partial_must_haves", []), ("cv_info", None)):
        data[field] = _loads(data[field], default)
    return data


def list_jobs(path=DB_PATH):
    """Every stored job with its requirements split into Must-Have / Preferred."""
    with connect(path) as conn:
        rows = conn.execute(
            """SELECT j.*, COUNT(c.id) AS candidates FROM jobs j
               LEFT JOIN candidates c ON c.job_id = j.job_id
               GROUP BY j.job_id ORDER BY j.job_title""").fetchall()
    jobs = []
    for row in rows:
        requirements = _loads(row["requirements"], [])
        jobs.append({"job_id": row["job_id"], "job_title": row["job_title"],
                     "candidates": row["candidates"], "updated_at": row["updated_at"],
                     "must_have": [r for r in requirements if r.get("must_have")],
                     "preferred": [r for r in requirements if not r.get("must_have")]})
    return jobs


GROUP_ORDER = """CASE grp WHEN 'Meets all Must-Have requirements' THEN 0
                 WHEN 'Needs further review' THEN 1 ELSE 2 END"""


def get_candidates(job_id, group=None, shortlisted_only=False, path=DB_PATH):
    """The candidates of one job, in report order (qualified by rank first)."""
    sql = "SELECT * FROM candidates WHERE job_id = ?"
    params = [job_id]
    if group:
        sql += " AND grp = ?"
        params.append(group)
    if shortlisted_only:
        sql += " AND shortlisted = 1"
    sql += f" ORDER BY {GROUP_ORDER}, rank IS NULL, rank, score DESC, name"
    with connect(path) as conn:
        return [_candidate_dict(r) for r in conn.execute(sql, params).fetchall()]


def candidates_dataframe(job_id, path=DB_PATH):
    """The candidates of one job as a pandas table (for the interface)."""
    columns = ["id", "group", "rank", "shortlisted", "name", "email", "score",
               "preferred_score", "must_haves_met", "preferred_met", "hr_decision",
               "original_filename"]
    rows = get_candidates(job_id, path=path)
    table = pd.DataFrame([{c: r[c] for c in columns} for r in rows], columns=columns)
    table["rank"] = table["rank"].astype("Int64")
    return table


def get_candidate(candidate_id, path=DB_PATH):
    """One candidate with every requirement result and its evidence."""
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        if row is None:
            raise StorageError(f"No candidate with id {candidate_id}")
        results = conn.execute(
            "SELECT * FROM match_results WHERE candidate_id = ? ORDER BY rowid",
            (candidate_id,)).fetchall()
    candidate = _candidate_dict(row)
    candidate["results"] = []
    for r in results:
        item = dict(r)
        item.pop("candidate_id")
        item["must_have"] = bool(item["must_have"])
        item["needs_manual_check"] = bool(item["needs_manual_check"])
        item["evidence"] = _loads(item["evidence"], [])
        candidate["results"].append(item)
    return candidate


def set_hr_decision(candidate_id, decision, note=None, path=DB_PATH):
    """Record HR's decision: shortlist, review_later, reject (or pending)."""
    if decision not in HR_DECISIONS:
        raise StorageError(f"Decision must be one of: {', '.join(HR_DECISIONS)}")
    with connect(path) as conn:
        changed = conn.execute(
            "UPDATE candidates SET hr_decision = ?, hr_note = ?, hr_updated_at = ? "
            "WHERE id = ?", (decision, note, _now(), candidate_id)).rowcount
    if not changed:
        raise StorageError(f"No candidate with id {candidate_id}")


def statistics(job_id, path=DB_PATH):
    """Counts per group and per HR decision for one job."""
    with connect(path) as conn:
        groups = dict(conn.execute(
            "SELECT grp, COUNT(*) FROM candidates WHERE job_id = ? GROUP BY grp",
            (job_id,)).fetchall())
        decisions = dict(conn.execute(
            "SELECT hr_decision, COUNT(*) FROM candidates WHERE job_id = ? "
            "GROUP BY hr_decision", (job_id,)).fetchall())
        shortlisted = conn.execute(
            "SELECT COUNT(*) FROM candidates WHERE job_id = ? AND shortlisted = 1",
            (job_id,)).fetchone()[0]
    return {"total": sum(groups.values()), "groups": groups,
            "shortlisted": shortlisted, "hr_decisions": decisions}


if __name__ == "__main__":
    stored_jobs = list_jobs()
    if not stored_jobs:
        print(f"No results stored yet in {DB_PATH}. Run 'python main.py' first.")
    for stored in stored_jobs:
        print(f"\n{stored['job_title']} ({stored['job_id']}): "
              f"{stored['candidates']} candidate(s)")
        table = candidates_dataframe(stored["job_id"])
        print("  (no candidates yet)" if table.empty else table.to_string(index=False))
