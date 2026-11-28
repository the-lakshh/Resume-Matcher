"""app.py - Streamlit interface.  Run from the project root:  streamlit run app.py
All prediction logic lives in predict.py; this file only collects input and shows results.
"""
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict
from preprocessing import extract_text_from_pdf

st.set_page_config(page_title="Resume-Job Match Evaluator", page_icon="📄", layout="wide")
REPORTS = Path("reports")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.chip {display:inline-block; padding:3px 11px; margin:3px 5px 3px 0; border-radius:14px;
       font-size:0.85rem; border:1px solid transparent;}
.chip-ok {background:#e6f4ea; color:#137333; border-color:#b7dfc4;}
.chip-miss {background:#fce8e6; color:#c5221f; border-color:#f4b9b4;}
.chip-neutral {background:#eef1f6; color:#3c4858; border-color:#d5dbe5;}
.score-card {border-radius:14px; padding:18px 22px; border:1px solid rgba(128,128,128,0.35);}
.score-num {font-size:3.2rem; font-weight:700; line-height:1.1;}
.score-label {font-size:1.15rem; font-weight:600; margin-bottom:4px;}
</style>
""", unsafe_allow_html=True)

LABEL_COLOR = {"Suitable": "#137333", "Partially Suitable": "#b06000", "Unsuitable": "#c5221f"}
STATUS = {"meets": ("Meets requirement", "ok"), "below": ("Below requirement", "miss"),
          "unknown": ("Unknown: information missing", "neutral"), "not_required": ("No requirement stated", "neutral")}

EXAMPLE_RESUME = ("Summary: ML engineer.\nSkills: Python, Docker, K8s, MLflow, Airflow, AWS\n"
                  "Experience: 4 years of professional experience.\nEducation: B.Tech in Computer Science")
EXAMPLE_JD = ("Job Title: MLOps Engineer\nRequired skills: python, docker, kubernetes, mlflow.\n"
              "Preferred skills: airflow, aws.\nMinimum 2 years of experience required.\n"
              "Education: Bachelor's degree in a relevant field.")
EVIDENCE_HELP = ("Computed directly from the extracted skills, experience and education with fixed weights "
                 "(mandatory skills 55%, preferred skills 15%, experience 15%, education 15%). "
                 "It is a cross-check on the model score; unknown parts are left out, not counted as failures.")


def load_example():
    st.session_state["resume_mode"] = "Paste text"
    st.session_state["resume_text"] = EXAMPLE_RESUME
    st.session_state["jd_text"] = EXAMPLE_JD
    st.session_state["result"], st.session_state["pdf_text"] = None, None


def clear_all():
    st.session_state["resume_text"], st.session_state["jd_text"] = "", ""
    st.session_state["result"], st.session_state["pdf_text"] = None, None


def chips(items, kind):
    if not items:
        return "<span class='chip chip-neutral'>none</span>"
    return "".join(f"<span class='chip chip-{kind}'>{html.escape(str(i))}</span>" for i in items)


def badge(status):
    text, kind = STATUS.get(status, (status, "neutral"))
    return f"<span class='chip chip-{kind}'>{html.escape(text)}</span>"


def score_card(res):
    label, score = res["suitability"], res["match_score"]
    color = LABEL_COLOR.get(label, "#5f6368")
    num = f"{score:.0f}" if score is not None else "N/A"
    st.markdown(
        f"<div class='score-card'><div class='score-label' style='color:{color}'>{html.escape(label)}</div>"
        f"<div class='score-num' style='color:{color}'>{num}"
        f"<span style='font-size:1.2rem;opacity:.6'> / 100</span></div>"
        f"<div style='opacity:.7'>Match score from the trained model</div></div>", unsafe_allow_html=True)


def show_result(res, pdf_text):
    bd = res.get("score_breakdown")
    st.divider()
    c1, c2, c3 = st.columns([1.1, 1.7, 1.2])
    with c1:
        score_card(res)
    with c2:
        st.markdown("##### Match breakdown")
        if bd:
            for name, comp in bd["components"].items():
                title = name.replace("_", " ").capitalize()
                if comp["percent"] is None:
                    st.caption(f"{title}: not assessed ({comp['detail']})")
                else:
                    st.write(f"{title}: **{comp['percent']:.0f}%**")
                    st.progress(int(round(comp["percent"])))
                    st.caption(comp["detail"])
        else:
            st.caption("No breakdown available (insufficient input).")
    with c3:
        st.markdown("##### Reliability")
        conf = res.get("confidence")
        st.metric("Model confidence", f"{conf:.0%}" if conf is not None else "N/A")
        ev = bd["evidence_score"] if bd else None
        st.metric("Evidence score", f"{ev:.0f} / 100" if ev is not None else "N/A", help=EVIDENCE_HELP)
        if res["needs_human_review"]:
            st.warning("Needs human review")

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("##### Matched skills")
        st.markdown(chips(res["matched_skills"], "ok"), unsafe_allow_html=True)
    with s2:
        st.markdown("##### Missing mandatory skills")
        st.markdown(chips(res["missing_mandatory_skills"], "miss"), unsafe_allow_html=True)
        if res["missing_mandatory_skills"]:
            st.caption("If you genuinely have these skills, show them with concrete project or work evidence.")

    e1, e2 = st.columns(2)
    for col, title, key in ((e1, "Experience assessment", "experience_assessment"),
                            (e2, "Qualification assessment", "qualification_assessment")):
        with col:
            st.markdown(f"##### {title}")
            st.markdown(badge(res[key]["status"]), unsafe_allow_html=True)
            st.write(res[key]["detail"])

    st.markdown("##### Prediction explanation")
    st.info(res["explanation"])
    for w in res["warnings"]:
        st.caption(f"Note: {w}")

    st.download_button("Download result (JSON)", json.dumps(res, indent=2),
                       file_name="match_result.json", mime="application/json")
    with st.expander("How the score is calculated"):
        st.write(res["score_method"])
        if res["class_probabilities"]:
            st.dataframe(pd.DataFrame({"Class": list(res["class_probabilities"]),
                                       "Probability": list(res["class_probabilities"].values())}),
                         hide_index=True)
    if pdf_text is not None:
        with st.expander("Text extracted from the PDF (check it looks right)"):
            st.text(pdf_text[:3000] or "(no text extracted)")
    with st.expander("Raw JSON output"):
        st.json(res)


def load_metrics():
    path = REPORTS / "model_comparison.csv"
    if not path.exists():
        return None, None
    df = pd.read_csv(path)
    ml = df[~df["model"].str.startswith("Baseline")].sort_values("cv_f1", ascending=False)
    return df, ml.iloc[0]


def performance_tab():
    st.warning("These numbers were measured on a held-out test split of SYNTHETIC data. They show how well the model "
               "reproduces our documented labelling rule, not how well it predicts real hiring decisions.")
    df, best = load_metrics()
    if df is None:
        st.info("Run `python train.py` and `python evaluation.py` first to create the reports.")
        return
    st.subheader(f"Selected model: {best['model']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{best['test_accuracy']:.1%}")
    m2.metric("Precision (macro)", f"{best['test_precision']:.1%}")
    m3.metric("Recall (macro)", f"{best['test_recall']:.1%}")
    m4.metric("F1-score (macro)", f"{best['test_f1']:.1%}")
    st.caption("A score of 100% would signal leakage or an easy dataset, so these values are reported as measured.")
    st.subheader("All models and baselines")
    cols = ["model", "cv_f1", "train_f1", "test_accuracy", "test_precision", "test_recall", "test_f1"]
    st.dataframe(df[cols].round(3), hide_index=True)
    if (REPORTS / "classification_report.txt").exists():
        st.subheader("Per-class report")
        st.text((REPORTS / "classification_report.txt").read_text(encoding="utf-8"))
    i1, i2 = st.columns(2)
    for col, name, caption in ((i1, "confusion_matrix.png", "Confusion matrix (held-out test set)"),
                               (i2, "model_comparison.png", "Model comparison")):
        if (REPORTS / name).exists():
            col.image(str(REPORTS / name), caption=caption)
    if (REPORTS / "feature_importance.png").exists():
        st.image(str(REPORTS / "feature_importance.png"), caption="Features the model relies on")
    seg_path = REPORTS / "performance_by_segment.csv"
    if seg_path.exists():
        st.subheader("Accuracy by group (small groups are noisy)")
        seg = pd.read_csv(seg_path)
        seg = seg[seg["segment_type"] != "mandatory-skill coverage"][["segment_type", "segment", "n", "accuracy"]]
        st.dataframe(seg.round(3), hide_index=True)
    st.subheader("What these numbers do not tell you")
    st.markdown("- They say nothing about accuracy on real resumes or real hiring outcomes.\n"
                "- Labels come from a rule plus 6% deliberate label noise, so about 6% of test labels are wrong by design.\n"
                "- Groups with few rows (see the `n` column) cannot support firm conclusions.")


def about_tab():
    st.markdown("""
**How it works**
1. Text is cleaned; skills, years of experience and education level are extracted from the resume and the job description.
2. Features are built: mandatory-skill coverage, preferred-skill coverage, skill overlap, experience gap, education gap, TF-IDF cosine similarity.
3. A trained model (selected by cross-validation among Logistic Regression, SVM and Random Forest) predicts Suitable, Partially Suitable or Unsuitable.
4. The match score is the model's expected suitability (0 to 100). The evidence score, computed directly from the extracted facts, is shown as a cross-check; a large gap between the two triggers a warning.

**Safeguards**
- Missing information (for example no experience on the resume) is reported as *unknown*, never as a mismatch.
- Empty or unreadable input returns *Insufficient Information* instead of a guess.
- Inputs outside the range seen in training are capped, and the tool warns when the model and the evidence disagree.

**Limitations**
- Trained on synthetic data; not validated on real hiring outcomes.
- Field of study is not checked. Skills written only in free prose may be missed.
- The score must not be used as an automated hiring decision. Always keep a human in the loop.
""")


# ------------------------------------ page ------------------------------------
st.title("Resume - Job Match Evaluator")
st.caption("Research prototype trained on synthetic data. Use it to support, never to replace, human review.")
tab_eval, tab_perf, tab_about = st.tabs(["Evaluate", "Model performance and trust", "How it works and limits"])

with tab_eval:
    left, right = st.columns(2)
    with left:
        st.subheader("Candidate resume")
        mode = st.radio("Resume input method", ["Paste text", "Upload PDF"], horizontal=True, key="resume_mode")
        pdf = None
        if mode == "Paste text":
            st.text_area("Resume text", height=280, key="resume_text",
                         placeholder="Skills: Python, SQL\nExperience: 3 years\nEducation: B.Tech in Computer Science")
        else:
            pdf = st.file_uploader("Upload resume (PDF)", type=["pdf"])
    with right:
        st.subheader("Job description")
        st.text_area("Job description text", height=330, key="jd_text",
                     placeholder="Required skills: python, sql\nMinimum 2 years of experience required.")

    b1, b2, b3, _ = st.columns([1, 1, 1, 4])
    run = b1.button("Evaluate match", type="primary")
    b2.button("Load example", on_click=load_example)
    b3.button("Clear", on_click=clear_all)

    if run:
        if mode == "Upload PDF" and pdf is None:
            st.warning("Please upload a PDF resume first.")
        else:
            try:
                with st.spinner("Analysing..."):
                    if mode == "Upload PDF":
                        text = extract_text_from_pdf(pdf.getvalue())
                        st.session_state["pdf_text"] = text
                    else:
                        text = st.session_state.get("resume_text", "")
                        st.session_state["pdf_text"] = None
                    st.session_state["result"] = predict(text, st.session_state.get("jd_text", ""))
            except Exception as exc:
                st.session_state["result"] = None
                st.error(f"Could not process this input ({type(exc).__name__}): {exc}")

    if st.session_state.get("result"):
        show_result(st.session_state["result"], st.session_state.get("pdf_text"))

with tab_perf:
    performance_tab()

with tab_about:
    about_tab()