"""Steps 9 and 11 - Must-Have filtering and candidate ranking.

Takes the per-requirement results of Step 8 and sorts candidates into
three groups for HR:

    1. Meets all Must-Haves       every Must-Have is "Meets".
                                  Ranked by overall score, best first.
    2. Needs further review       no Must-Have is failed, but at least one
                                  is only partially met; also CVs that could
                                  not be read automatically.
    3. Does not meet Must-Haves   at least one Must-Have is "Does Not Meet".

IMPORTANT: this is a recommendation, not a decision. Nobody is rejected by
the program. Every candidate stays in the report with the reasons and the
evidence, so HR can check and overrule any result.

Score (0-100) = points earned / points possible, where
    Meets = 1 point, Partially Meets = 0.5, Does Not Meet = 0
    and a Must-Have counts MUST_HAVE_WEIGHT times an optional requirement.

Ranking (Step 11):
    Must-Have and Preferred (optional) requirements are kept apart.
    Qualified candidates all meet every Must-Have, so they are ranked by
    the requirements that remain: the Preferred score (0-100, Preferred
    requirements only) first, then the overall score.
    The best SHORTLIST_SIZE qualified candidates form the shortlist.
    Candidates who miss a Must-Have stay in the report for HR, sorted with
    the fewest missing Must-Haves first.
    candidates_table() turns the report into a pandas table for the
    interface, and save_report_csv() exports it.

Run on the stored CVs:  python -m src.ranking
"""
import json
import logging
import os
from datetime import datetime, timezone

import pandas as pd

from src.config import MUST_HAVE_WEIGHT, REPORT_PATH, SHORTLIST_SIZE
from src.matching import MEETS, NOT_MET, PARTIAL, match_candidate

logger = logging.getLogger(__name__)

QUALIFIED = "Meets all Must-Have requirements"
NEEDS_REVIEW = "Needs further review"
NOT_QUALIFIED = "Does not meet one or more Must-Have requirements"

POINTS = {MEETS: 1.0, PARTIAL: 0.5, NOT_MET: 0.0}
DISCLAIMER = ("These results are recommendations to support HR. They are not "
              "hiring decisions. Please review the evidence before deciding.")


def calculate_score(results):
    """Overall match score from 0 to 100 (Must-Haves weigh more)."""
    earned = possible = 0.0
    for result in results:
        weight = MUST_HAVE_WEIGHT if result["must_have"] else 1
        earned += POINTS[result["status"]] * weight
        possible += weight
    return round(100 * earned / possible, 1) if possible else 0.0


def calculate_preferred_score(results):
    """Score (0-100) on the Preferred (optional) requirements only.

    None when the job has no Preferred requirements.
    """
    preferred = [r for r in results if not r["must_have"]]
    if not preferred:
        return None
    return round(100 * sum(POINTS[r["status"]] for r in preferred) / len(preferred), 1)


def requirement_counts(results, must_have):
    """How many Must-Have (or Preferred) requirements are met, partly met, not met."""
    chosen = [r for r in results if r["must_have"] == must_have]
    return {"total": len(chosen),
            "met": sum(r["status"] == MEETS for r in chosen),
            "partially_met": sum(r["status"] == PARTIAL for r in chosen),
            "not_met": sum(r["status"] == NOT_MET for r in chosen)}


def classify(outcome):
    """Decide the group of one candidate and explain why.

    `outcome` is the result of matching.match_candidate().
    """
    candidate = {
        "candidate": outcome["candidate"],
        "score": None,
        "preferred_score": None,
        "rank": None,
        "shortlisted": False,
        "must_haves": requirement_counts(outcome["results"], True),
        "preferred": requirement_counts(outcome["results"], False),
        "failed_must_haves": [],
        "partial_must_haves": [],
        "summary": outcome["summary"],
        "results": outcome["results"],
        "similarity_method": outcome.get("similarity_method"),
    }
    if not outcome["analysed"]:
        candidate["group"] = NEEDS_REVIEW
        candidate["explanation"] = outcome["note"]
        return candidate

    must_haves = [r for r in outcome["results"] if r["must_have"]]
    # A Must-Have that could not be evaluated is not "missing": HR checks it.
    manual = [r for r in must_haves if r.get("needs_manual_check")]
    failed = [r for r in must_haves if r["status"] == NOT_MET and r not in manual]
    partial = [r for r in must_haves if r["status"] == PARTIAL] + manual
    candidate["score"] = calculate_score(outcome["results"])
    candidate["preferred_score"] = calculate_preferred_score(outcome["results"])
    candidate["failed_must_haves"] = [r["requirement_id"] for r in failed]
    candidate["partial_must_haves"] = [r["requirement_id"] for r in partial]

    def listed(items):
        return "; ".join(f"{r['requirement_id']} {r['requirement']}" for r in items)

    met = len(must_haves) - len(failed) - len(partial)
    if failed:
        candidate["group"] = NOT_QUALIFIED
        candidate["explanation"] = (
            f"No evidence was found for {len(failed)} of {len(must_haves)} "
            f"Must-Have requirement(s): {listed(failed)}.")
        if partial:
            candidate["explanation"] += f" Partially met: {listed(partial)}."
    elif partial:
        candidate["group"] = NEEDS_REVIEW
        candidate["explanation"] = (
            f"No Must-Have is missing, but {len(partial)} of {len(must_haves)} "
            f"are only partially met or could not be checked automatically, and "
            f"need a human decision: {listed(partial)}.")
    else:
        candidate["group"] = QUALIFIED
        optional = [r for r in outcome["results"] if not r["must_have"]]
        optional_met = sum(r["status"] == MEETS for r in optional)
        candidate["explanation"] = (
            f"All {met} Must-Have requirement(s) are met with evidence from the CV. "
            f"{optional_met} of {len(optional)} optional requirement(s) are fully met.")
    return candidate


def _ranking_key(candidate):
    """Qualified candidates: every Must-Have is met, so the remaining
    (Preferred) requirements decide first, then the overall score."""
    preferred = candidate["preferred_score"]
    return (-(preferred if preferred is not None else 0), -(candidate["score"] or 0),
            -candidate["summary"].get("meets", 0), candidate["candidate"]["name"].lower())


def _review_key(candidate):
    """Needs review: scored candidates by score; unreadable CVs at the end."""
    return (candidate["score"] is None, -(candidate["score"] or 0),
            candidate["candidate"]["name"].lower())


def _not_qualified_key(candidate):
    """Not qualified: closest to qualifying first (fewest missing Must-Haves)."""
    return (len(candidate["failed_must_haves"]), -(candidate["score"] or 0),
            candidate["candidate"]["name"].lower())


def _requirement_lists(job):
    if not job:
        return None
    return {"must_have": [{"id": r["id"], "requirement": r["requirement"]}
                          for r in job["requirements"] if r["must_have"]],
            "preferred": [{"id": r["id"], "requirement": r["requirement"]}
                          for r in job["requirements"] if not r["must_have"]]}


def rank_candidates(outcomes, job_title=None, shortlist_size=SHORTLIST_SIZE, job=None):
    """Group and rank all candidates. Returns the screening report.

    shortlist_size: how many of the best qualified candidates are
    shortlisted (None or 0 = all of them).
    """
    groups = {QUALIFIED: [], NEEDS_REVIEW: [], NOT_QUALIFIED: []}
    for outcome in outcomes:
        candidate = classify(outcome)
        groups[candidate["group"]].append(candidate)
    groups[QUALIFIED].sort(key=_ranking_key)
    groups[NEEDS_REVIEW].sort(key=_review_key)
    groups[NOT_QUALIFIED].sort(key=_not_qualified_key)

    # Only candidates who meet every Must-Have receive a rank number.
    limit = shortlist_size or len(groups[QUALIFIED])
    for position, candidate in enumerate(groups[QUALIFIED], start=1):
        candidate["rank"] = position
        candidate["shortlisted"] = position <= limit
    shortlist = [c for c in groups[QUALIFIED] if c["shortlisted"]]

    return {
        "job_title": job_title or (job or {}).get("job_title"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "requirements": _requirement_lists(job),
        "total_candidates": len(outcomes),
        "statistics": {
            "qualified": len(groups[QUALIFIED]),
            "needs_review": len(groups[NEEDS_REVIEW]),
            "not_qualified": len(groups[NOT_QUALIFIED]),
            "shortlisted": len(shortlist),
        },
        "shortlist_size": shortlist_size,
        "shortlist": [{"rank": c["rank"], "name": c["candidate"]["name"],
                       "email": c["candidate"]["email"], "score": c["score"],
                       "preferred_score": c["preferred_score"]} for c in shortlist],
        "qualified": groups[QUALIFIED],
        "needs_review": groups[NEEDS_REVIEW],
        "not_qualified": groups[NOT_QUALIFIED],
    }


def screen_candidates(job, records, embedder=None, today=None,
                      shortlist_size=SHORTLIST_SIZE):
    """Steps 8 and 9 together: match every CV record, then group and rank."""
    outcomes = [match_candidate(job, record, embedder, today) for record in records]
    return rank_candidates(outcomes, job.get("job_title"), shortlist_size, job)


def save_report(report, path=REPORT_PATH):
    """Store the full report (with all evidence) as JSON for HR."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# Table for the user interface (pandas)
# ---------------------------------------------------------------------------
TABLE_COLUMNS = ["group", "rank", "shortlisted", "name", "email", "score",
                 "preferred_score", "must_haves_met", "preferred_met",
                 "missing_must_haves", "partial_must_haves", "explanation", "cv_file"]


def candidates_table(report):
    """All candidates of a report as one pandas DataFrame, one row each.

    Order: qualified (by rank), then needs review, then not qualified.
    """
    rows = []
    for key in ("qualified", "needs_review", "not_qualified"):
        for c in report[key]:
            must, pref = c.get("must_haves") or {}, c.get("preferred") or {}
            rows.append({
                "group": c["group"],
                "rank": c["rank"],
                "shortlisted": c.get("shortlisted", False),
                "name": c["candidate"]["name"],
                "email": c["candidate"].get("email"),
                "score": c["score"],
                "preferred_score": c.get("preferred_score"),
                "must_haves_met": f"{must.get('met', 0)}/{must.get('total', 0)}",
                "preferred_met": f"{pref.get('met', 0)}/{pref.get('total', 0)}",
                "missing_must_haves": ", ".join(c["failed_must_haves"]),
                "partial_must_haves": ", ".join(c["partial_must_haves"]),
                "explanation": c["explanation"],
                "cv_file": c["candidate"].get("cv_file"),
            })
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    table["rank"] = table["rank"].astype("Int64")  # whole numbers, empty when unranked
    return table


def shortlist_table(report):
    """Only the shortlisted candidates, best first."""
    table = candidates_table(report)
    return table[table["shortlisted"]].reset_index(drop=True)


def save_report_csv(report, path):
    """Export the candidates table as CSV (opens in Excel)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    # utf-8-sig so Excel shows Arabic and accented names correctly.
    candidates_table(report).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_report(path):
    """Read a saved JSON report back (used by the API and the interface)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_report(report, details=True):
    """Readable screening report."""
    lines = ["=" * 78,
             f"SCREENING REPORT - {report['job_title']}",
             f"{report['total_candidates']} candidate(s) | {report['disclaimer']}",
             "=" * 78]

    def add_group(title, members, note):
        lines.append(f"\n{title} ({len(members)})")
        lines.append(f"  {note}")
        if not members:
            lines.append("  (none)")
        for c in members:
            label = f"#{c['rank']} " if c["rank"] else "- "
            score = "not scored" if c["score"] is None else f"score {c['score']:g}/100"
            if c.get("preferred_score") is not None and c["group"] == QUALIFIED:
                score += f", preferred {c['preferred_score']:g}/100"
            if c.get("shortlisted"):
                score += " | SHORTLISTED"
            lines.append(f"\n  {label}{c['candidate']['name']} "
                         f"<{c['candidate']['email']}> | {score}")
            lines.append(f"     {c['explanation']}")
            if not details:
                continue
            for r in c["results"]:
                if r["status"] == MEETS:
                    continue  # show only what HR needs to look at
                priority = "MUST-HAVE" if r["must_have"] else "optional"
                lines.append(f"     * {r['requirement_id']} [{priority}] {r['status']}: "
                             f"{r['explanation']}")
                lines.extend(f"         Evidence: {quote}" for quote in r["evidence"])

    size = report.get("shortlist_size")
    shortlist = report.get("shortlist") or []
    lines.append(f"\nSHORTLIST ({'top ' + str(size) if size else 'all qualified'}): "
                 + (", ".join(f"#{c['rank']} {c['name']}" for c in shortlist) or "(none)"))
    add_group("1. MEETS ALL MUST-HAVE REQUIREMENTS", report["qualified"],
              "Ranked by the Preferred requirements, then the overall score, best first.")
    add_group("2. NEEDS FURTHER REVIEW", report["needs_review"],
              "No Must-Have is missing, but something needs a human decision.")
    add_group("3. DOES NOT MEET ONE OR MORE MUST-HAVE REQUIREMENTS", report["not_qualified"],
              "Kept for HR review. Not rejected automatically. "
              "Fewest missing Must-Haves first.")
    return "\n".join(lines)


if __name__ == "__main__":
    from src.job_description import JobDescriptionError, load_job
    from src.text_extractor import load_cv_records

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    try:
        current_job = load_job()
    except JobDescriptionError as e:
        raise SystemExit(f"Job description problem: {e}")
    stored = load_cv_records()
    if not stored:
        raise SystemExit("No stored CVs. Run 'python main.py' first.")
    final_report = screen_candidates(current_job, stored)
    print(format_report(final_report))
    print(f"\nFull report with all evidence saved to: {save_report(final_report)}")
