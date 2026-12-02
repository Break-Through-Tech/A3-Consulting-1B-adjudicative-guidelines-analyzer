"""Streamlit demo: SEAD-4 case analyzer.  Run:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src.analyze import DISCLAIMER, analyze_case
from src.llm_extract import llm_configured

SAMPLE = (
    "The Applicant is a 34-year-old logistics coordinator for a defense contractor. After losing "
    "his job in 2021, he accumulated about $38,000 in delinquent credit card and medical debt. "
    "He did not contact the creditors for two years and made no payments until 2023, when he "
    "enrolled in a debt management plan and paid two of the six accounts. On his security "
    "clearance application, he answered \"No\" to the question about debts more than 120 days "
    "delinquent. He later told an investigator he was embarrassed and had hoped to resolve the "
    "debts before anyone asked. (Fictional example for demonstration.)"
)

st.set_page_config(page_title="SEAD-4 Case Analyzer", layout="wide")
st.title("SEAD-4 Case Analyzer")
st.caption(DISCLAIMER)

with st.sidebar:
    st.header("Settings")
    k = st.slider("Precedents to retrieve", 3, 15, 8)
    use_llm = st.checkbox("LLM extraction (disqualifiers / mitigators)", value=llm_configured())
    if use_llm and not llm_configured():
        st.warning("Set LLM_API_KEY before launching the app to enable this.")
    st.markdown("Quotes from the LLM are checked against your text. "
                "AG paragraph numbers are **not** verified.")

if "facts_text" not in st.session_state:
    st.session_state.facts_text = ""

tab_text, tab_file = st.tabs(["Paste facts", "Upload decision (PDF/TXT)"])
text, kind = "", "facts"
with tab_text:
    if st.button("Load fictional sample"):
        st.session_state.facts_text = SAMPLE
    text = st.text_area("Factual narrative (200+ characters, no verdict language)",
                        key="facts_text", height=220)
with tab_file:
    upload = st.file_uploader("A full DOHA decision with a 'Findings of Fact' heading",
                              type=["pdf", "txt"])
    if upload is not None:
        if upload.name.lower().endswith(".pdf"):
            import fitz  # PyMuPDF

            with fitz.open(stream=upload.read(), filetype="pdf") as doc:
                text = "\n".join(page.get_text() for page in doc)
        else:
            text = upload.read().decode("utf-8", errors="replace")
        kind = "decision"
        st.success(f"Loaded {len(text):,} characters; treating as a full decision.")

if st.button("Analyze", type="primary") and text.strip():
    try:
        with st.spinner("Classifying, retrieving precedents, extracting evidence..."):
            result = analyze_case(text, kind, use_llm and llm_configured(), k)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("Outcome signals")
    c1, c2, c3 = st.columns(3)
    outcome = result["outcome_classifier"]
    with c1:
        st.markdown("**TF-IDF classifier**")
        if "error" in outcome:
            st.warning(outcome["error"])
        else:
            st.metric("Predicted", outcome["predicted_outcome"])
            st.bar_chart(pd.Series(outcome["uncalibrated_probabilities"]))
    with c2:
        st.markdown("**Precedent vote**")
        vote = result["precedent_outcome_vote"]
        if result["retrieval_error"]:
            st.warning(result["retrieval_error"])
        elif vote:
            st.metric("Leans", max(vote, key=vote.get))
            st.bar_chart(pd.Series(vote))
    with c3:
        st.markdown("**Guidelines**")
        g = result["guideline_classifier"]
        if "error" in g:
            st.warning(g["error"])
        else:
            st.metric("Classifier", ", ".join(g["predicted_guidelines"]) or "none")
            st.caption("Score per letter is uncalibrated.")
            st.bar_chart(pd.Series({k_: v for k_, v in g["uncalibrated_scores"].items() if v is not None}))
        support = result["precedent_guideline_support"]
        if support:
            st.caption("Neighbor support: " + ", ".join(f"{a} {b:.0%}" for a, b in support.items()))
    if (isinstance(outcome, dict) and "predicted_outcome" in outcome
            and result["precedent_outcome_vote"]
            and max(result["precedent_outcome_vote"], key=result["precedent_outcome_vote"].get)
            != outcome["predicted_outcome"]):
        st.info("The classifier and precedent vote disagree. A human reviewer should look closely.")
    st.caption("Both are baselines trained on historical labels. Probabilities are not calibrated "
               "confidence scores.")

    st.subheader("Disqualifiers and mitigators")
    ext = result["extraction"]
    if ext["error"]:
        st.info(ext["error"])
    for item in ext["items"]:
        badge = "✅ quote verified" if item["verified"] else "⚠️ quote NOT found in your text"
        st.markdown(f"**{item['type'].title()}** · Guideline {item['guideline']} · "
                    f"{item['ag_paragraph']} · {badge}")
        st.markdown(f"> {item['quote']}")
        st.write(item["explanation"])
    if ext["items"]:
        st.caption(f"Model: {ext['model']}. Only quotes are programmatically verified.")

    st.subheader("Similar precedents")
    for p in result["precedents"]:
        label = (f"{p['case_number']} · recorded {p['outcome']} · "
                 f"guidelines {', '.join(p['guidelines']) or 'n/a'} · similarity {p['score']:.2f}")
        with st.expander(label):
            left, right = st.columns(2)
            left.markdown("**Your facts (best match)**")
            left.write(p["your_passage"])
            right.markdown("**Precedent facts**")
            right.write(p["their_passage"])

    st.download_button("Download full result (JSON)", json.dumps(result, indent=2),
                       file_name="sead4_analysis.json", mime="application/json")
