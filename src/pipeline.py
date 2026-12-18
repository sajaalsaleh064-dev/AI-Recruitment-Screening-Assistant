"""Automate the CV screening process: every step joined in one workflow.

One call to run_screening() does a complete screening run:

    1. Load the open jobs              job/*.json (one file per job)
    2. Collect new CVs from Gmail      for every new application email:
                                         link it to a job
                                         download its PDF / DOCX files
                                         skip a CV that was already stored
                                         extract the text, store a record
    3. AI extraction                   candidate information for every stored
                                       CV that does not have it yet (Ollama)
    4. Matching and ranking            one report per job
    5. Save the results                JSON + CSV report per job, and every job,
                                       candidate and result in SQLite
                                       (src/storage.py) for the interface
    6. Run summary                     counts, skipped files and problems

Safety rules of the workflow:
    - One bad email, file or CV never stops the run. The problem is logged,
      written to the run summary, and the workflow moves on.
    - An email is marked as processed only when nothing in it needs to be
      tried again (a network error during download is retried next run,
      an unsupported or corrupted file is not).
    - The same CV is stored only once per job: files are compared by their
      SHA-256 fingerprint, so a candidate who sends the same CV twice, or
      an email that is retried, does not create a second candidate.
    - If Gmail or Ollama is not available, the run continues with what it
      can do (for example it still screens the CVs that are already stored).

The program only RECOMMENDS. Nobody is rejected automatically.

Run:  python main.py            (or: python -m src.pipeline)
"""
import json
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src import config
from src.ai_extraction import extract_cv_information
from src.attachment_downloader import save_cv_attachments
from src.email_processor import fetch_new_application_emails, mark_processed
from src.job_description import JobDescriptionError, job_for_email, load_jobs
from src.ollama_client import OllamaError, check_ollama, generate_json
from src.ranking import (NEEDS_REVIEW, NOT_QUALIFIED, QUALIFIED, format_report,
                         rank_candidates, save_report, save_report_csv)
from src.storage import latest_per_candidate, save_screening
from src.text_extractor import build_cv_record, load_cv_records, save_cv_record

logger = logging.getLogger(__name__)


@dataclass
class WorkflowPaths:
    """Where the workflow reads and writes. Tests point these at a temp folder."""
    job_dir: str = config.JOB_DIR
    processed_ids: str = config.PROCESSED_IDS_PATH
    cv_dir: str = config.CV_DOWNLOAD_DIR
    records_dir: str = config.EXTRACTED_DIR
    reports_dir: str = config.REPORTS_DIR
    summary_path: str = config.RUN_SUMMARY_PATH
    db_path: str = config.DB_PATH


@dataclass
class RunSummary:
    """What happened during one run. Saved as JSON for HR and the UI."""
    started_at: str = field(default_factory=lambda: _now())
    finished_at: str = None
    jobs: list = field(default_factory=list)
    gmail: dict = field(default_factory=lambda: {"status": "not run", "message": ""})
    emails_found: int = 0
    emails_processed: int = 0
    emails_to_retry: int = 0
    cvs_saved: int = 0
    duplicate_cvs: int = 0
    files_skipped: int = 0
    unreadable_cvs: int = 0
    ai: dict = field(default_factory=lambda: {"status": "not run", "message": "",
                                              "analysed": 0, "failed": 0})
    stored_cvs: int = 0
    older_cvs_replaced: int = 0
    reports: dict = field(default_factory=dict)
    unassigned_cvs: list = field(default_factory=list)
    issues: list = field(default_factory=list)

    def add_issue(self, stage, item, message):
        """Remember a problem that did not stop the run."""
        self.issues.append({"stage": stage, "item": item, "message": message})

    def to_dict(self):
        return dict(self.__dict__)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _remove_file(path):
    try:
        os.remove(path)
    except OSError as e:
        logger.warning("Could not remove duplicate file %s: %s", path, e)


# ---------------------------------------------------------------------------
# 1. Linking CVs to jobs and spotting duplicates
# ---------------------------------------------------------------------------
def link_record_to_job(record, job, reason):
    """Store which job a CV record belongs to (None = HR must choose)."""
    record["job_id"] = job["job_id"] if job else None
    record["job_title"] = job.get("job_title") if job else None
    record["job_link_reason"] = reason
    return record


def known_cv_fingerprints(records):
    """Return {(job_id, sha256): record file} for the CVs already stored."""
    known = {}
    for record in records:
        if record.get("cv_sha256"):
            known[(record.get("job_id"), record["cv_sha256"])] = record.get(
                "record_file") or record.get("cv_file")
    return known


# ---------------------------------------------------------------------------
# 2. Gmail -> stored CV records
# ---------------------------------------------------------------------------
def process_email(service, email, jobs, known, summary, paths):
    """Handle one application email from download to stored CV records.

    Returns the new records. Marks the email as processed unless one of its
    files hit a temporary problem and should be tried again next run.
    """
    filenames = [a["filename"] for a in email.get("attachments", [])]
    job, reason = job_for_email(email.get("subject"), email.get("body"), jobs, filenames)
    if job is None:
        logger.warning("Message %s: %s", email["message_id"], reason)

    stored, retry = [], False
    for download in save_cv_attachments(service, email, dest_dir=paths.cv_dir):
        if download["status"] != "saved":
            retry = retry or download.get("retryable", False)
            summary.files_skipped += 1
            summary.add_issue("download", download["filename"],
                              f"{download['status']}: {download['reason']}")
            continue

        key = (job["job_id"] if job else None, download.get("sha256"))
        if download.get("sha256") and key in known:
            summary.duplicate_cvs += 1
            logger.info("%s is the same file as %s, not stored again",
                        download["filename"], known[key])
            _remove_file(download["path"])
            continue

        record = link_record_to_job(build_cv_record(download), job, reason)
        record["record_file"] = save_cv_record(record, dest_dir=paths.records_dir)
        known[key] = record["record_file"]
        stored.append(record)
        summary.cvs_saved += 1
        if record["extraction"]["status"] != "ok":
            summary.unreadable_cvs += 1
            summary.add_issue("text extraction", download["filename"],
                              record["extraction"]["reason"])

    if retry:
        summary.emails_to_retry += 1
        logger.warning("Message %s will be tried again next run", email["message_id"])
    else:
        mark_processed(email["message_id"], path=paths.processed_ids)
        summary.emails_processed += 1
    return stored


def collect_new_cvs(service, jobs, summary, paths, max_emails=config.MAX_EMAILS_PER_RUN):
    """Read new application emails and store their CVs. Returns new records."""
    known = known_cv_fingerprints(load_cv_records(paths.records_dir))
    emails = fetch_new_application_emails(service, max_results=max_emails,
                                          processed_path=paths.processed_ids)
    summary.emails_found = len(emails)
    new_records = []
    for email in emails:
        try:
            new_records.extend(process_email(service, email, jobs, known, summary, paths))
        except Exception as e:  # one broken email must not stop the others
            logger.exception("Message %s failed", email.get("message_id"))
            summary.emails_to_retry += 1
            summary.add_issue("email", email.get("subject") or email.get("message_id"),
                              f"{type(e).__name__}: {e}")
    return new_records


# ---------------------------------------------------------------------------
# 3. AI extraction for stored CVs that are not analysed yet
# ---------------------------------------------------------------------------
def analyse_new_cvs(records, summary, paths, llm=generate_json, check_llm=check_ollama):
    """Add "cv_info" to every readable record that does not have it yet."""
    pending = [r for r in records
               if r["extraction"]["status"] == "ok" and not r.get("cv_info")]
    if not pending:
        summary.ai.update(status="ok", message="No new CVs to analyse")
        return
    try:
        check_llm()
    except OllamaError as e:
        summary.ai.update(status="skipped", message=str(e))
        summary.add_issue("ai extraction", f"{len(pending)} CV(s)", str(e))
        return

    for record in pending:
        name = record.get("original_filename") or record.get("cv_file")
        logger.info("Analysing %s with the LLM...", name)
        try:
            record["cv_info"] = extract_cv_information(record["cv_text"], llm=llm)
            record.pop("cv_info_error", None)
            summary.ai["analysed"] += 1
        except Exception as e:  # LLM errors, bad JSON, timeouts...
            record["cv_info_error"] = f"{type(e).__name__}: {e}"
            summary.ai["failed"] += 1
            summary.add_issue("ai extraction", name, record["cv_info_error"])
        try:
            save_cv_record(record, dest_dir=paths.records_dir)
        except OSError as e:
            summary.add_issue("saving", name, f"Could not save record: {e}")
    summary.ai["status"] = "ok" if not summary.ai["failed"] else "partly failed"


# ---------------------------------------------------------------------------
# 4. Matching and ranking, one report per job
# ---------------------------------------------------------------------------
def _failed_outcome(job, record, error):
    """Stand-in result when matching crashed: HR reviews this CV by hand."""
    return {
        "candidate": {
            "name": (record.get("cv_info") or {}).get("name")
                    or record.get("candidate", {}).get("name_from_email") or "Unknown",
            "email": record.get("candidate", {}).get("email_from_email", ""),
            "message_id": record.get("message_id"),
            "cv_file": record.get("cv_file"),
        },
        "job_title": job.get("job_title"),
        "analysed": False, "results": [], "summary": {},
        "note": (f"Automatic matching failed ({type(error).__name__}: {error}). "
                 "This CV needs manual review by HR."),
    }


def _link_old_records(records, jobs, paths):
    """Records stored before job linking existed get a job now."""
    for record in records:
        if "job_id" in record:
            continue
        job, reason = job_for_email(record.get("email_subject"), "", jobs,
                                    [record.get("original_filename") or ""])
        link_record_to_job(record, job, reason)
        try:
            save_cv_record(record, dest_dir=paths.records_dir)
        except OSError as e:
            logger.warning("Could not update %s: %s", record.get("cv_file"), e)


def screen_jobs(jobs, records, summary, paths, match_fn=None, embedder=None,
                shortlist_size=config.SHORTLIST_SIZE):
    """Compare every CV with its job, then rank and save one report per job."""
    if match_fn is None:
        from src.matching import match_candidate as match_fn
    _link_old_records(records, jobs, paths)
    open_ids = {job["job_id"] for job in jobs}
    reports = {}

    for job in jobs:
        # One candidate per job: a newer CV from the same person replaces
        # the older one instead of creating a second candidate.
        job_records, older = latest_per_candidate(
            [r for r in records if r.get("job_id") == job["job_id"]])
        summary.older_cvs_replaced += len(older)
        outcomes = []
        for record in job_records:
            try:
                outcomes.append(match_fn(job, record, embedder))
            except Exception as e:
                logger.exception("Matching failed for %s", record.get("cv_file"))
                summary.add_issue("matching", record.get("original_filename"),
                                  f"{type(e).__name__}: {e}")
                outcomes.append(_failed_outcome(job, record, e))
        report = rank_candidates(outcomes, job.get("job_title"), shortlist_size, job)
        report["job_id"] = job["job_id"]
        path = save_report(report, os.path.join(paths.reports_dir, f"{job['job_id']}.json"))
        try:
            csv_path = save_report_csv(report, os.path.join(paths.reports_dir,
                                                            f"{job['job_id']}.csv"))
        except OSError as e:  # e.g. the CSV is open in Excel
            csv_path = None
            summary.add_issue("saving", f"{job['job_id']}.csv", str(e))
        try:
            in_database = save_screening(job, job_records, report, paths.db_path)
        except sqlite3.Error as e:
            in_database = 0
            summary.add_issue("saving", paths.db_path, f"Database error: {e}")
        reports[job["job_id"]] = report
        summary.reports[job["job_id"]] = {
            "job_title": job.get("job_title"), "path": path,
            "candidates": report["total_candidates"],
            "qualified": len(report["qualified"]),
            "needs_review": len(report["needs_review"]),
            "not_qualified": len(report["not_qualified"]),
            "shortlisted": len(report["shortlist"]),
            "csv_path": csv_path,
            "stored_in_database": in_database,
        }

    for record in records:
        if record.get("job_id") not in open_ids:
            reason = record.get("job_link_reason") or ""
            if record.get("job_id"):
                reason = f"Job '{record['job_id']}' is no longer open"
            summary.unassigned_cvs.append({
                "file": record.get("original_filename"),
                "sender": record.get("candidate", {}).get("email_from_email"),
                "subject": record.get("email_subject"),
                "reason": reason,
            })
    return reports


# ---------------------------------------------------------------------------
# 5. The whole run
# ---------------------------------------------------------------------------
def save_run_summary(summary, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2, ensure_ascii=False)
    return path


def run_screening(use_gmail=True, max_emails=config.MAX_EMAILS_PER_RUN, service=None,
                  llm=generate_json, check_llm=check_ollama, match_fn=None,
                  embedder=None, paths=None, shortlist_size=config.SHORTLIST_SIZE):
    """Run the complete screening workflow once. Returns (summary, reports).

    Every argument has a sensible default; they exist so the tests can swap
    Gmail, the LLM and the matcher for fakes.
    """
    paths = paths or WorkflowPaths()
    summary = RunSummary()
    reports = {}

    try:
        jobs = load_jobs(paths.job_dir)
    except JobDescriptionError as e:
        summary.add_issue("jobs", paths.job_dir, str(e))
        summary.finished_at = _now()
        save_run_summary(summary, paths.summary_path)
        return summary, reports
    summary.jobs = [{"job_id": j["job_id"], "job_title": j.get("job_title")} for j in jobs]

    if use_gmail:
        try:
            if service is None:
                from src.gmail_client import get_gmail_service
                service = get_gmail_service()
            collect_new_cvs(service, jobs, summary, paths, max_emails)
            summary.gmail["status"] = "ok"
        except Exception as e:  # login problem, no internet, Gmail API error
            logger.error("Gmail step failed: %s", e)
            summary.gmail.update(status="failed", message=f"{type(e).__name__}: {e}")
            summary.add_issue("gmail", "collection", summary.gmail["message"])
    else:
        summary.gmail.update(status="skipped", message="Gmail collection was turned off")

    records = load_cv_records(paths.records_dir)
    summary.stored_cvs = len(records)
    analyse_new_cvs(records, summary, paths, llm=llm, check_llm=check_llm)
    reports = screen_jobs(jobs, records, summary, paths, match_fn, embedder,
                          shortlist_size)

    summary.finished_at = _now()
    save_run_summary(summary, paths.summary_path)
    return summary, reports


def _note(message):
    return f" ({message})" if message else ""


def format_run_summary(summary):
    """Short, readable overview of one run."""
    s = summary
    lines = ["=" * 78, "SCREENING RUN SUMMARY", "=" * 78,
             f"Open jobs         : {', '.join(j['job_title'] or j['job_id'] for j in s.jobs) or '-'}",
             f"Gmail             : {s.gmail['status']}" + _note(s.gmail["message"]),
             f"New emails        : {s.emails_found} found, {s.emails_processed} processed, "
             f"{s.emails_to_retry} to retry next run",
             f"CV files          : {s.cvs_saved} stored, {s.duplicate_cvs} duplicate(s) "
             f"skipped, {s.files_skipped} skipped/invalid, {s.unreadable_cvs} unreadable",
             f"AI extraction     : {s.ai['status']} - {s.ai['analysed']} analysed, "
             f"{s.ai['failed']} failed" + _note(s.ai["message"]),
             f"CVs in the system : {s.stored_cvs} ({s.older_cvs_replaced} older CV(s) "
             "replaced by a newer one from the same candidate)"]
    for job_id, r in s.reports.items():
        lines.append(f"\n{r['job_title']} ({job_id}): {r['candidates']} candidate(s) -> "
                     f"{r['qualified']} {QUALIFIED.lower()}, "
                     f"{r['needs_review']} {NEEDS_REVIEW.lower()}, "
                     f"{r['not_qualified']} {NOT_QUALIFIED.lower()}")
        lines.append(f"  Shortlist: {r.get('shortlisted', 0)} candidate(s)")
        lines.append(f"  Report: {r['path']}")
        if r.get("csv_path"):
            lines.append(f"  Table : {r['csv_path']}")
    if s.reports:
        lines.append(f"\nAll results are stored in the database: {config.DB_PATH}")
    if s.unassigned_cvs:
        lines.append(f"\n{len(s.unassigned_cvs)} CV(s) not linked to an open job "
                     "(HR must choose the job):")
        for item in s.unassigned_cvs:
            lines.append(f"  - {item['file']} from {item['sender']}: {item['reason']}")
    if s.issues:
        lines.append(f"\n{len(s.issues)} problem(s) handled without stopping the run:")
        for issue in s.issues:
            lines.append(f"  - [{issue['stage']}] {issue['item']}: {issue['message']}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    run_summary, run_reports = run_screening()
    for run_report in run_reports.values():
        print("\n" + format_report(run_report, details=False))
    print("\n" + format_run_summary(run_summary))
