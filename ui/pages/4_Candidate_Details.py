"""One candidate: CV, matching results, missing requirements, evidence, HR decision."""
import pandas as pd
import streamlit as st

from common import (DECISION_LABELS, DISCLAIMER, GROUP_LABELS, STATUS_ICONS, api, call,
                    choose_job, setup)

setup("Candidate Details", "🔎")
st.caption(DISCLAIMER)

job = choose_job()
candidates = call(api().candidates, job["job_id"])
if not candidates:
    st.info("This job has no candidates yet.")
    st.stop()

ids = [c["id"] for c in candidates]
names = {c["id"]: f"{c['rank'] or '–'}. {c['name'] or 'Unknown'} · "
                  f"{GROUP_LABELS.get(c['group'], c['group'])}" for c in candidates}
current = st.session_state.get("candidate_id")
candidate_id = st.selectbox("Candidate", ids, index=ids.index(current) if current in ids
                            else 0, format_func=names.get)
st.session_state["candidate_id"] = candidate_id
c = call(api().candidate, candidate_id)

# ----- summary ----------------------------------------------------------------
st.subheader(c["name"] or "Unknown candidate")
st.write(f"📧 {c['email'] or '—'}" + (f" · 📞 {', '.join(c['phones'])}" if c.get("phones")
                                      else ""))
m = st.columns(4)
m[0].metric("Result", GROUP_LABELS.get(c["group"], c["group"]))
m[1].metric("Rank", c["rank"] or "—")
m[2].metric("Score", f"{c['score']:.0f}%" if c["score"] is not None else "—")
m[3].metric("Preferred", f"{c['preferred_score']:.0f}%" if c["preferred_score"] is not None
            else "—")
if c.get("explanation"):
    st.info(c["explanation"])

missing = [r for r in c["results"] if r["must_have"] and r["status"] !=
           "Meets the Requirement"]
if missing:
    st.error("**Missing or partly met Must-Haves:** " +
             "; ".join(f"{r['requirement']} ({r['status']})" for r in missing))
elif c["results"]:
    st.success("Meets every Must-Have requirement.")

# ----- HR decision ------------------------------------------------------------
st.subheader("HR decision")
with st.form("decision"):
    options = list(DECISION_LABELS)
    decision = st.radio("Decision", options, index=options.index(c["hr_decision"]),
                        format_func=DECISION_LABELS.get, horizontal=True)
    note = st.text_input("Note (optional)", value=c.get("hr_note") or "")
    if st.form_submit_button("💾 Save decision", type="primary"):
        call(api().set_decision, candidate_id, decision, note)
        st.success(f"Saved: {DECISION_LABELS[decision]}")

# ----- matching results and evidence -----------------------------------------
st.subheader("Matching results")
for r in c["results"]:
    icon = STATUS_ICONS.get(r["status"], "•")
    tag = "Must-Have" if r["must_have"] else "Preferred"
    flag = " · ⚠️ check by hand" if r.get("needs_manual_check") else ""
    with st.expander(f"{icon} {r['requirement']} · {tag} · {r['status']}{flag}"):
        if r.get("explanation"):
            st.write(r["explanation"])
        if r.get("similarity") is not None:
            st.caption(f"Similarity {r['similarity']:.2f} · method: {r.get('method')}")
        if r.get("evidence"):
            st.markdown("**Evidence from the CV:**")
            for line in r["evidence"]:
                st.markdown(f"> {line}")
        else:
            st.caption("No evidence found in the CV.")

# ----- the CV -------------------------------------------------------------------
st.subheader("CV")
info = c.get("cv_info") or {}
if info:
    left, right = st.columns(2)
    left.markdown("**Skills:** " + (", ".join(info.get("skills") or []) or "—"))
    left.markdown("**Languages:** " + (", ".join(
        l if isinstance(l, str) else l.get("language", "") for l in info.get("languages")
        or []) or "—"))
    right.markdown("**Certifications:** " + (", ".join(
        x if isinstance(x, str) else x.get("name", "") for x in info.get("certifications")
        or []) or "—"))
    if info.get("work_experience"):
        st.markdown("**Experience**")
        st.dataframe(pd.DataFrame(info["work_experience"]), hide_index=True,
                     use_container_width=True)
    if info.get("education"):
        st.markdown("**Education**")
        st.dataframe(pd.DataFrame(info["education"]), hide_index=True,
                     use_container_width=True)
else:
    st.caption("The AI did not analyse this CV (unreadable file or AI not available).")

try:
    cv = api().candidate_cv(candidate_id)
except Exception as e:  # missing file: show it, keep the page usable
    st.warning(f"Original CV not available: {e}")
else:
    st.download_button(f"⬇️ Download original CV ({c.get('original_filename')})", cv,
                       file_name=c.get("original_filename") or "cv")
