"""Shared helpers for the Streamlit pages (page setup, job picker, labels)."""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_client import ApiClient, ApiError  # noqa: E402

GROUP_LABELS = {
    "Meets all Must-Have requirements": "✅ Qualified",
    "Needs further review": "🟡 Needs review",
    "Does not meet one or more Must-Have requirements": "❌ Not qualified",
}
GROUP_FILTERS = {"All": None, "✅ Qualified": "qualified",
                 "🟡 Needs review": "needs_review", "❌ Not qualified": "not_qualified"}
DECISION_LABELS = {"pending": "⏳ Pending", "shortlist": "⭐ Shortlist",
                   "review_later": "🕒 Review later", "reject": "🚫 Reject"}
STATUS_ICONS = {"Meets the Requirement": "✅", "Partially Meets the Requirement": "🟡",
                "Does Not Meet the Requirement": "❌"}
DISCLAIMER = ("Results are recommendations to support HR. They are not hiring "
              "decisions: always check the CV before deciding.")


def setup(title, icon="🧑‍💼"):
    st.set_page_config(page_title=f"{title} · AI Recruitment Assistant", page_icon=icon,
                       layout="wide")
    st.title(f"{icon} {title}")


@st.cache_resource
def api():
    return ApiClient()


def call(function, *args, **kwargs):
    """Call the API; on failure show the error and stop the page."""
    try:
        return function(*args, **kwargs)
    except ApiError as e:
        st.error(f"⚠️ {e}")
        st.stop()


def choose_job(label="Job", key="job_id"):
    """A job picker that remembers the choice across pages. Returns the job."""
    jobs = call(api().jobs)
    if not jobs:
        st.info("There is no job yet. Create one on the **Create Job** page.")
        st.stop()
    ids = [j["job_id"] for j in jobs]
    current = st.session_state.get(key)
    index = ids.index(current) if current in ids else 0
    names = {j["job_id"]: f"{j.get('job_title') or j['job_id']} ({j['candidates']} candidates)"
             for j in jobs}
    chosen = st.selectbox(label, ids, index=index, format_func=names.get)
    st.session_state[key] = chosen
    return next(j for j in jobs if j["job_id"] == chosen)


def requirement_line(req):
    years = f" · {req['min_years']:g}+ years" if req.get("min_years") else ""
    return f"**{req['id']}** · {req['category']} · {req['requirement']}{years}"
