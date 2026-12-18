"""The ranked candidates of a job."""
import pandas as pd
import streamlit as st

from common import (DECISION_LABELS, DISCLAIMER, GROUP_FILTERS, GROUP_LABELS, api, call,
                    choose_job, setup)

setup("Candidates", "🏆")
st.caption(DISCLAIMER)

job = choose_job()
c1, c2 = st.columns([2, 1])
group = c1.radio("Show", list(GROUP_FILTERS), horizontal=True)
shortlisted = c2.toggle("Shortlist only")
candidates = call(api().candidates, job["job_id"], GROUP_FILTERS[group], shortlisted)

if not candidates:
    st.info("No candidates here yet. Start a screening on the Home page.")
    st.stop()

req_names = {r["id"]: r["requirement"] for r in job["requirements"]}
table = pd.DataFrame([{
    "id": c["id"],
    "rank": c["rank"],
    "⭐": "⭐" if c["shortlisted"] else "",
    "name": c["name"],
    "email": c["email"],
    "group": GROUP_LABELS.get(c["group"], c["group"]),
    "score %": c["score"],
    "preferred %": c["preferred_score"],
    "Must-Haves met": c.get("must_haves_met") or "—",
    "missing Must-Haves": ", ".join(req_names.get(i, i) for i in
                                    c.get("failed_must_haves") or []),
    "HR decision": DECISION_LABELS.get(c["hr_decision"], c["hr_decision"]),
} for c in candidates])
table["rank"] = table["rank"].astype("Int64")

st.write(f"{len(table)} candidate(s). Click a row to open the candidate.")
selection = st.dataframe(
    table, hide_index=True, use_container_width=True, on_select="rerun",
    selection_mode="single-row", column_config={
        "id": None,
        "score %": st.column_config.ProgressColumn("score %", min_value=0, max_value=100,
                                                   format="%.0f"),
        "preferred %": st.column_config.NumberColumn(format="%.0f")})

st.download_button("⬇️ Download as CSV", table.drop(columns=["id"]).to_csv(index=False)
                   .encode("utf-8-sig"), file_name=f"{job['job_id']}_candidates.csv",
                   mime="text/csv")

rows = selection.selection.rows if selection else []
if rows:
    st.session_state["candidate_id"] = int(table.iloc[rows[0]]["id"])
    st.switch_page("pages/4_Candidate_Details.py")
