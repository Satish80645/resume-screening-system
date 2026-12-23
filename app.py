import re
import pandas as pd
import streamlit as st
from engine import screen

st.set_page_config(page_title="Resume Screening", layout="wide")
st.title("AI resume screening")
st.caption("A shortlist aid. A recruiter should review resumes before any decision.")

with st.sidebar:
    st.header("Score weights")
    weights = {k: st.slider(k.title(), 0, 100, v) for k, v in
               [("skills", 50), ("semantic", 25), ("experience", 15), ("education", 10)]}

jd = st.text_area("Job description", height=220, placeholder="Paste the full job description")
found = re.search(r"(\d+)\s*(?:\+|-\s*\d+)?\s*(?:years?|yrs?)", jd.lower())
min_years = st.number_input("Minimum years of experience", 0.0, 40.0, float(found.group(1)) if found else 0.0, 0.5)
uploads = st.file_uploader("Resumes (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True)

if not jd.strip() or not uploads:
    st.info("Add a job description and at least one resume. Ranking updates automatically.")
    st.stop()

with st.spinner("Screening resumes"):
    rows, failed, method, need = screen(jd, [(f.name, f.getvalue()) for f in uploads], weights, min_years)

if failed:
    st.warning("Could not read these (scanned or nearly empty), so check them by hand: " + ", ".join(failed))
if not need:
    st.warning("No known skills found in the job description. Add them to SKILLS in engine.py.")
if rows:
    st.write(f"Required skills: {', '.join(sorted(need)) or 'none detected'}. Similarity method: {method}.")
    df = pd.DataFrame(rows)
    df.index += 1
    st.dataframe(df, use_container_width=True, column_config={
        "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})
    st.download_button("Download ranking (CSV)", df.to_csv(index_label="Rank"), "ranking.csv", "text/csv")