"""predict.py
Public API (works without Streamlit):
    predict(resume, job_description)               -> JSON-serialisable dict
    predict_from_pdf(pdf_path_or_bytes, job_desc)  -> same dict
Run the built-in demo and self-check:  python predict.py
"""
import difflib
import json
import re
import warnings
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import (EDU_NAMES, FEATURE_COLUMNS, analyze_pair, clean_text,
                           extract_text_from_pdf, pair_features)

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "resume_matcher.joblib"
MAX_CHARS = 60000          # safety limit for very long inputs
MIN_CHARS = 20             # below this there is nothing to assess
DISAGREE_POINTS = 40       # model score vs evidence score gap that triggers a warning
ORDINAL = {"Unsuitable": 0.0, "Partially Suitable": 0.5, "Suitable": 1.0}
WEIGHTS = {"mandatory_skills": 0.55, "preferred_skills": 0.15, "experience": 0.15, "education": 0.15}
SCORE_METHOD = ("match_score = 100 x (0.0 x P(Unsuitable) + 0.5 x P(Partially Suitable) + 1.0 x P(Suitable)), "
                "using the class probabilities of the trained model. It measures similarity to the synthetic "
                "labelling rule, not real hiring outcomes.")
EVIDENCE_NOTE = ("Sanity check computed directly from the extracted evidence with fixed weights "
                 "(mandatory skills 55%, preferred skills 15%, experience 15%, education 15%). Parts that are "
                 "unknown are left out, not counted as failures.")
REQUIRED_KEYS = {"match_score", "suitability", "matched_skills", "missing_mandatory_skills",
                 "experience_assessment", "qualification_assessment", "explanation"}
_BUNDLE = None


def _load_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH} not found. Run 'python train.py' first.")
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def _in_text(skill, text_lower):
    return re.search(r"(?<![a-z0-9+#.])" + re.escape(skill) + r"(?![a-z0-9+#])", text_lower) is not None


def _analyze(resume, jd):
    """preprocessing.analyze_pair + rescue of JD skills that appear in the resume's free text."""
    a = analyze_pair(resume, jd)
    rs = set(a["resume_skills"])
    mand, pref = set(a["jd_mandatory"]), set(a["jd_preferred"])
    text = resume.lower()
    rescued = sorted(s for s in (mand | pref) if s not in rs and len(s) >= 3 and _in_text(s, text))
    rs |= set(rescued)
    a.update(resume_skills=sorted(rs), matched_mandatory=sorted(mand & rs),
             missing_mandatory=sorted(mand - rs), matched_preferred=sorted(pref & rs))
    return a, rescued


def _features(a, resume, jd, fb):
    f = pair_features(a)
    if not a["jd_preferred"]:          # no preferred skills listed: neutral, not "0% matched"
        f["pref_coverage"] = f["mand_coverage"]
    xr = fb.vectorizer.transform([clean_text(resume)])
    xj = fb.vectorizer.transform([clean_text(jd)])
    f["tfidf_cosine"] = float(xr.multiply(xj).sum())
    return pd.DataFrame([f], columns=FEATURE_COLUMNS).astype(float)


def _clip_to_training_range(X, ranges):
    """Cap each feature at the min/max seen in training so the SVM never extrapolates."""
    clipped = {}
    if not ranges:
        return X, clipped
    for col, (lo, hi) in ranges.items():
        v = float(X.at[0, col])
        if v < lo or v > hi:
            clipped[col] = (v, lo, hi)
            X.at[0, col] = min(max(v, lo), hi)
    return X, clipped


def _experience_assessment(a):
    ry, jy = a["resume_years"], a["jd_min_years"]
    base = {"resume_years": ry, "required_years": jy}
    if jy is None and ry is None:
        return {"status": "unknown", **base, "detail": "Neither the resume nor the job description states "
                "experience, so it was not assessed."}
    if jy is None or jy == 0:
        have = f"the resume states {ry:g} years" if ry is not None else "the resume does not state experience"
        return {"status": "not_required", **base, "detail": f"The job description sets no minimum "
                f"experience; {have}."}
    if ry is None:
        return {"status": "unknown", **base, "detail": f"The job description asks for at least {jy:g} years, "
                "but the resume does not state experience. This is missing information, not a confirmed gap."}
    if ry >= jy:
        return {"status": "meets", **base, "detail": f"Meets the requirement: {ry:g} years stated vs {jy:g} required."}
    return {"status": "below", **base, "detail": f"Below the requirement: {ry:g} years stated vs {jy:g} required "
            f"(gap {jy - ry:g} years)."}


def _qualification_assessment(a):
    rl, jl = a["resume_edu_level"], a["jd_edu_level"]
    base = {"resume_level": EDU_NAMES.get(rl), "required_level": EDU_NAMES.get(jl)}
    if jl is None and rl is None:
        return {"status": "unknown", **base, "detail": "Neither the resume nor the job description states "
                "education, so it was not assessed."}
    if jl is None:
        return {"status": "not_required", **base, "detail": f"The job description states no education "
                f"requirement; the resume lists {EDU_NAMES[rl]}."}
    if rl is None:
        return {"status": "unknown", **base, "detail": f"The job description asks for {EDU_NAMES[jl]} or higher, "
                "but the resume does not state education. This is missing information, not a confirmed mismatch."}
    if rl >= jl:
        return {"status": "meets", **base, "detail": f"Meets the requirement: {EDU_NAMES[rl]} stated vs "
                f"{EDU_NAMES[jl]} required (field of study is not checked)."}
    return {"status": "below", **base, "detail": f"Below the stated level: {EDU_NAMES[rl]} vs {EDU_NAMES[jl]} required."}


def _component(percent, detail, weight):
    return {"percent": None if percent is None else round(percent, 1), "detail": detail, "weight": weight}


def _score_breakdown(a, exp, qual):
    """Percentage per area, computed directly from the extracted evidence."""
    mand, pref = a["jd_mandatory"], a["jd_preferred"]
    nm, npf = len(a["matched_mandatory"]), len(a["matched_preferred"])
    comps = {
        "mandatory_skills": _component(100.0 * nm / len(mand) if mand else None,
                                       f"{nm} of {len(mand)} required skills matched", WEIGHTS["mandatory_skills"]),
        "preferred_skills": _component(100.0 * npf / len(pref) if pref else None,
                                       f"{npf} of {len(pref)} preferred skills matched" if pref
                                       else "No preferred skills listed in the job description",
                                       WEIGHTS["preferred_skills"]),
    }
    if exp["status"] == "meets":
        ep = 100.0
    elif exp["status"] == "below":
        ep = 100.0 * exp["resume_years"] / exp["required_years"]
    else:
        ep = None
    comps["experience"] = _component(ep, exp["detail"], WEIGHTS["experience"])
    if qual["status"] == "meets":
        qp = 100.0
    elif qual["status"] == "below":
        qp = 50.0 if (a["jd_edu_level"] - a["resume_edu_level"]) == 1 else 0.0
    else:
        qp = None
    comps["education"] = _component(qp, qual["detail"], WEIGHTS["education"])
    known = [(c["weight"], c["percent"]) for c in comps.values() if c["percent"] is not None]
    evidence = sum(w * p for w, p in known) / sum(w for w, _ in known) if known else None
    return {"components": comps, "evidence_score": None if evidence is None else round(evidence, 1),
            "note": EVIDENCE_NOTE}


def _confidence_level(c):
    return "high" if c >= 0.75 else "medium" if c >= 0.6 else "low"


def _insufficient(reason):
    """Not enough usable input: refuse to guess instead of calling the candidate unsuitable."""
    unknown = {"status": "unknown", "detail": "Not assessed (insufficient input)."}
    return {"match_score": None, "suitability": "Insufficient Information", "matched_skills": [],
            "missing_mandatory_skills": [], "experience_assessment": dict(unknown),
            "qualification_assessment": dict(unknown),
            "explanation": f"No prediction was made. {reason} Missing or unreadable input is not treated "
                           "as evidence that the candidate is unsuitable.",
            "confidence": None, "class_probabilities": {}, "warnings": [reason],
            "needs_human_review": True, "score_breakdown": None, "feature_values": {},
            "score_method": SCORE_METHOD}


def predict(resume, job_description):
    resume = resume[:MAX_CHARS] if isinstance(resume, str) else ""
    jd = job_description[:MAX_CHARS] if isinstance(job_description, str) else ""
    if len(resume.strip()) < MIN_CHARS:
        return _insufficient("The resume text is empty or too short to assess.")
    if len(jd.strip()) < MIN_CHARS:
        return _insufficient("The job description is empty or too short to assess.")

    bundle = _load_bundle()
    a, rescued = _analyze(resume, jd)
    if not a["jd_mandatory"]:
        return _insufficient("No skill requirements could be recognised in the job description. "
                             "List them, for example 'Required skills: python, sql'.")

    model = bundle["model"]
    X = _features(a, resume, jd, bundle["feature_builder"])
    X, clipped = _clip_to_training_range(X, bundle.get("feature_ranges"))
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    label = classes[int(proba.argmax())]
    confidence = float(proba.max())
    score = 100.0 * sum(ORDINAL[c] * float(p) for c, p in zip(classes, proba))

    exp, qual = _experience_assessment(a), _qualification_assessment(a)
    breakdown = _score_breakdown(a, exp, qual)
    evidence = breakdown["evidence_score"]
    disagree = evidence is not None and abs(evidence - score) > DISAGREE_POINTS
    missing = a["missing_mandatory"]
    matched = sorted(set(a["matched_mandatory"]) | set(a["matched_preferred"]))

    warnings_out = []
    if a["mandatory_inferred"]:
        warnings_out.append("No explicit 'required' section was found in the job description, so every listed "
                            "skill was treated as mandatory.")
    if not a["jd_preferred"]:
        warnings_out.append("The job description lists no preferred skills; that part was treated as neutral.")
    if not a["resume_skills"]:
        warnings_out.append("No skills were recognised in the resume. The resume may use an unusual format; "
                            "treat this prediction as unreliable.")
    if rescued:
        warnings_out.append("Found in the resume text outside a skills list: " + ", ".join(rescued) + ".")
    near = {m: difflib.get_close_matches(m, a["resume_skills"], n=1, cutoff=0.8) for m in missing}
    near = {m: v[0] for m, v in near.items() if v}
    for m, v in near.items():
        warnings_out.append(f"'{m}' is missing, but the resume lists '{v}', which may be a spelling variant.")
    if clipped:
        parts = ", ".join(f"{c} ({v:g} capped to {min(max(v, lo), hi):g})" for c, (v, lo, hi) in clipped.items())
        warnings_out.append("Some inputs are outside the range seen in training and were capped so the model "
                            "does not extrapolate: " + parts + ".")
    if disagree:
        warnings_out.append(f"The model score ({score:.0f}) and the evidence score ({evidence:.0f}) differ by more "
                            f"than {DISAGREE_POINTS} points. Treat the result with caution.")

    n_mand = len(a["jd_mandatory"])
    miss_txt = f"; missing: {', '.join(missing)}." if missing else "."
    explanation = (f"The model rates this candidate '{label}' with {confidence:.0%} confidence "
                   f"({_confidence_level(confidence)}); match score {score:.0f}/100. "
                   f"Mandatory skills: {n_mand - len(missing)} of {n_mand} matched{miss_txt} "
                   f"Experience: {exp['detail']} Education: {qual['detail']} "
                   "Missing information is treated as unknown, not as a mismatch. This score comes from a model "
                   "trained on synthetic data and must not be used as a hiring decision.")

    return {"match_score": round(score, 1), "suitability": label, "matched_skills": matched,
            "missing_mandatory_skills": missing, "experience_assessment": exp,
            "qualification_assessment": qual, "explanation": explanation,
            "confidence": round(confidence, 3),
            "class_probabilities": {c: round(float(p), 3) for c, p in zip(classes, proba)},
            "score_breakdown": breakdown,
            "feature_values": {c: round(float(X.at[0, c]), 3) for c in FEATURE_COLUMNS},
            "warnings": warnings_out,
            "needs_human_review": bool(confidence < 0.6 or not a["resume_skills"] or near or disagree),
            "score_method": SCORE_METHOD}


def predict_from_pdf(pdf_source, job_description):
    """pdf_source: file path or raw bytes (e.g. a Streamlit upload's .getvalue())."""
    try:
        text = extract_text_from_pdf(pdf_source)
    except Exception as exc:
        return _insufficient(f"The PDF could not be read ({type(exc).__name__}).")
    if not text.strip():
        return _insufficient("No text could be extracted from the PDF. It may be a scanned image (OCR is not supported).")
    return predict(text, job_description)


# ------------------------------- demo / self-check -------------------------------
def _demo():
    jd_ml = ("Job Title: MLOps Engineer\nRequired skills: python, docker, kubernetes, mlflow.\n"
             "Preferred skills: airflow, aws.\nMinimum 2 years of experience required.\n"
             "Education: Bachelor's degree in a relevant field.")
    jd_data = ("Job Title: Analytics Engineer\nRequired skills: python, sql, dbt, snowflake.\n"
               "Minimum 3 years of experience required.\nEducation: Bachelor's degree in a relevant field.")
    jd_back = ("Job Title: Backend Developer\nRequired skills: python, django, sql, rest api.\n"
               "Minimum 2 years of experience required.\nEducation: Bachelor's degree in a relevant field.")
    jd_big = ("Job Title: Platform Engineer\nRequired skills: python, sql, docker, kubernetes, aws, git, linux, "
              "terraform, jenkins, ansible, bash.\nMinimum 2 years of experience required.\n"
              "Education: Bachelor's degree in a relevant field.")
    cases = [
        ("A strong match", "Summary: ML engineer.\nSkills: Python, Docker, K8s, MLflow, Airflow, AWS\n"
                           "Experience: 4 years of professional experience.\nEducation: B.Tech in Computer Science", jd_ml),
        ("B unseen skills + gaps", "Skills: Python, SQL, Tableau\nProjects: built dbt models for a sales dashboard.\n"
                                   "Experience: 1 year as a data analyst.\nEducation: MSc in Data Science", jd_data),
        ("C missing experience/edu", "Skills: Python, Django, SQL, REST API, PostgreSQL, Git", jd_back),
        ("D unrelated domain", "Skills: Photoshop, Illustrator, InDesign, Typography\n"
                               "Experience: 5 years as a graphic designer.\nEducation: Bachelor of Fine Arts", jd_back),
        ("E empty resume", "", jd_back),
        ("F 11 of 11 skills matched", "Skills: Python, SQL, Docker, Kubernetes, AWS, Git, Linux, Terraform, "
                                      "Jenkins, Ansible, Bash\nExperience: 4 years of professional experience.\n"
                                      "Education: B.Tech in Computer Science", jd_big),
    ]
    first = predict(cases[0][1], cases[0][2])
    print(json.dumps(first, indent=2))
    print("\n=== SUMMARY OF ALL DEMO CASES ===")
    for name, resume, jd in cases:
        out = predict(resume, jd)
        json.dumps(out)                                   # must be JSON-serialisable
        assert REQUIRED_KEYS <= set(out), f"missing keys in case {name}"
        ev = out["score_breakdown"]["evidence_score"] if out["score_breakdown"] else None
        print(f"{name:<26} score={str(out['match_score']):>5} | evidence={str(ev):>5} | {out['suitability']:<24} | "
              f"missing={out['missing_mandatory_skills']} | exp={out['experience_assessment']['status']} | "
              f"edu={out['qualification_assessment']['status']}")
    print("\nAll demo checks passed (keys present, JSON-serialisable, no crashes).")


if __name__ == "__main__":
    _demo()