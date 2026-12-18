"""Step 14 - The HR interface (Streamlit). This is the home page / dashboard.

Start the API first, then the interface (two terminals):
    uvicorn src.api:app --reload
    streamlit run ui/Home.py

Pages (left sidebar):
    Home                 statistics and "Start CV screening"
    Create Job           paste a job description; the AI extracts requirements
    Requirements         review the requirements and choose the Must-Haves
    Candidates           the ranked candidates of a job
    Candidate Details    CV, results, missing requirements, evidence, HR decision
"""
import pandas as pd
import streamlit as st

from common import (DISCLAIMER, GROUP_LABELS, api, call, choose_job, setup)

setup("AI Recruitment Screening Assistant")
st.caption(DISCLAIMER)

health = call(api().health)
st.success(f"Connected to the API · {health['jobs']} open job(s)")

# ---------------------------------------------------------------------------
# Start screening
# ---------------------------------------------------------------------------
st.header("Start CV screening")
st.write("Reads new applications from Gmail, extracts the CV text, analyses it with "
         "the local AI model, matches it against every open job and ranks the candidates.")
with st.form("screening"):
    c1, c2, c3 = st.columns(3)
    use_gmail = c1.toggle("Read new emails from Gmail", value=True,
                          help="Off: only re-screen the CVs already collected.")
    max_emails = c2.number_input("Max emails this run", 1, 500, 50)
    shortlist_size = c3.number_input("Shortlist size", 0, 1000, 20)
    start = st.form_submit_button("▶️ Start screening", type="primary")

if start:
    with st.spinner("Screening… this can take a few minutes for many CVs."):
        summary = call(api().run_screening, use_gmail, int(max_emails), int(shortlist_size))
    st.session_state["last_summary"] = summary
    st.success("Screening finished.")

summary = st.session_state.get("last_summary") or call(api().last_screening)
if summary:
    st.subheader("Last run")
    st.caption(f"Finished at {summary.get('finished_at') or '—'}")
    m = st.columns(5)
    m[0].metric("Emails processed", summary.get("emails_processed", 0))
    m[1].metric("New CVs", summary.get("cvs_saved", 0))
    m[2].metric("Duplicates skipped", summary.get("duplicate_cvs", 0))
    m[3].metric("CVs analysed by AI", summary.get("ai", {}).get("analysed", 0))
    m[4].metric("Files skipped", summary.get("files_skipped", 0))
    gmail, ai = summary.get("gmail", {}), summary.get("ai", {})
    if gmail.get("status") not in ("ok", "skipped"):
        st.warning(f"Gmail: {gmail.get('status')} — {gmail.get('message')}")
    if ai.get("status") not in ("ok", "not run"):
        st.warning(f"AI: {ai.get('status')} — {ai.get('message')}")
    if summary.get("unassigned_cvs"):
        st.warning(f"{len(summary['unassigned_cvs'])} CV(s) could not be linked to a job; "
                   "HR has to check them.")
    if summary.get("issues"):
        with st.expander(f"Problems during the run ({len(summary['issues'])})"):
            st.dataframe(pd.DataFrame(summary["issues"]), hide_index=True,
                         use_container_width=True)
else:
    st.info("No screening has been run yet.")

# ---------------------------------------------------------------------------
# Statistics per job
# ---------------------------------------------------------------------------
st.header("Application statistics")
job = choose_job()
stats = call(api().statistics, job["job_id"])
cols = st.columns(5)
cols[0].metric("Applications", stats["total"])
for col, (group, label) in zip(cols[1:4], GROUP_LABELS.items()):
    col.metric(label, stats["groups"].get(group, 0))
cols[4].metric("⭐ On shortlist", stats["shortlisted"])

if stats["total"]:
    decisions = {k: v for k, v in stats["hr_decisions"].items()}
    st.bar_chart(pd.Series({GROUP_LABELS.get(g, g): n for g, n in stats["groups"].items()},
                           name="candidates"), horizontal=True)
    st.caption("HR decisions so far: " + ", ".join(f"{k}: {v}" for k, v in decisions.items()))
    st.page_link("pages/3_Candidates.py", label="See the ranked candidates →")
