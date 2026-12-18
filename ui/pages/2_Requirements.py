"""Review the requirements of a job and choose which are Must-Have."""
import pandas as pd
import streamlit as st

from common import api, call, choose_job, setup

setup("Requirements", "✅")
st.write("Tick the requirements a candidate **must** have. All others are *Preferred*: "
         "they do not exclude anyone, they only help to rank the qualified candidates.")

job = choose_job()
table = pd.DataFrame([{"Must-Have": r["must_have"], "id": r["id"],
                       "category": r["category"], "requirement": r["requirement"],
                       "min years": r.get("min_years")} for r in job["requirements"]])
edited = st.data_editor(
    table, hide_index=True, use_container_width=True, key=f"editor_{job['job_id']}",
    disabled=["id", "category", "requirement", "min years"],
    column_config={"Must-Have": st.column_config.CheckboxColumn(
        "Must-Have", help="Candidates without it are not qualified")})

chosen = edited.loc[edited["Must-Have"], "id"].tolist()
st.caption(f"{len(chosen)} Must-Have · {len(edited) - len(chosen)} Preferred")
if not chosen:
    st.warning("No Must-Have selected: every candidate will count as qualified.")

if st.button("💾 Save Must-Haves", type="primary",
             disabled=chosen == job["must_have_ids"]):
    call(api().set_must_haves, job["job_id"], chosen)
    st.success("Saved. Run the screening again on the Home page to update the ranking.")
