"""Create a job: paste the job description, the AI extracts the requirements."""
import streamlit as st

from common import api, call, requirement_line, setup

setup("Create Job", "📝")
st.write("Paste the job advert. The local AI model extracts the requirements; you review "
         "them and choose the Must-Haves on the next page.")

with st.form("create_job"):
    title = st.text_input("Job title", placeholder="e.g. Python Developer")
    description = st.text_area("Job description", height=300,
                               placeholder="Responsibilities, required skills, experience, "
                                           "education, languages…")
    keywords = st.text_input(
        "Other names for this job (optional, comma separated)",
        help="Used to link application emails to this job, e.g. 'backend developer, "
             "python engineer'. The job title is always used.")
    job_id = st.text_input("Job id (optional)",
                           help="Short name of lower-case letters, digits and '-'. "
                                "Made from the title when empty.")
    submitted = st.form_submit_button("🤖 Extract requirements and create job",
                                      type="primary")

if submitted:
    if len(title.strip()) < 2 or len(description.strip()) < 30:
        st.error("Please enter a job title and a job description of at least 30 characters.")
        st.stop()
    with st.spinner("The AI is reading the job description…"):
        job = call(api().create_job, title.strip(), description.strip(),
                   [k.strip() for k in keywords.split(",") if k.strip()],
                   job_id.strip() or None)
    st.session_state["job_id"] = job["job_id"]
    st.success(f"Job **{job['job_title']}** created with {len(job['requirements'])} "
               "requirement(s).")
    st.subheader("Requirements found by the AI")
    for req in job["requirements"]:
        tag = "🔴 Must-Have" if req["must_have"] else "🔵 Preferred"
        st.markdown(f"- {tag} · {requirement_line(req)}")
    if job.get("unverified"):
        with st.expander("Ignored: the AI mentioned these, but they are not in the text"):
            for item in job["unverified"]:
                st.markdown(f"- {item['category']}: {item['value']}")
    st.page_link("pages/2_Requirements.py", label="Review and choose the Must-Haves →",
                 icon="✅")
