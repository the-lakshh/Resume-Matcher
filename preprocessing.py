"""preprocessing.py
Text cleaning, skill / experience / education extraction, and ML feature building.
Used by train.py, evaluation.py, predict.py and app.py.
"""
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# ---------------------------------------------------------------------------
# 1. Skill vocabulary (a SEED list, not a limit: unseen skills are also found
#    from "Skills:" / "Required skills:" lists, see extract_skills)
# ---------------------------------------------------------------------------
KNOWN_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "sql", "nosql",
    "html", "css", "react", "angular", "vue", "redux", "next.js", "node.js",
    "django", "flask", "fastapi", "spring boot", "rest api", "graphql", "git",
    "github", "docker", "kubernetes", "jenkins", "terraform", "ansible", "linux",
    "bash", "aws", "azure", "gcp", "ci/cd", "prometheus", "grafana", "mlops",
    "airflow", "mlflow", "machine learning", "deep learning", "nlp",
    "computer vision", "statistics", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "keras", "spark", "hadoop", "data visualization",
    "data analysis", "feature engineering", "etl", "tableau", "power bi", "excel",
    "looker", "google analytics", "mongodb", "postgresql", "mysql", "redis",
    "celery", "selenium", "cypress", "pytest", "jest", "postman", "api testing",
    "test automation", "jira", "webpack", "tailwind", "figma", "streamlit", "opencv",
]

# Different spellings -> one canonical skill name
SKILL_ALIASES = {
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "js": "javascript",
    "ts": "typescript", "postgres": "postgresql", "k8s": "kubernetes",
    "ml": "machine learning", "tf": "tensorflow", "powerbi": "power bi",
    "restful apis": "rest api", "restful api": "rest api", "rest apis": "rest api",
    "nodejs": "node.js", "node": "node.js", "reactjs": "react", "react.js": "react",
    "vuejs": "vue", "vue.js": "vue", "nextjs": "next.js", "tailwindcss": "tailwind",
    "cicd": "ci/cd", "gcloud": "gcp", "amazon web services": "aws",
}

_TERM_TO_CANON = {s: s for s in KNOWN_SKILLS}
_TERM_TO_CANON.update(SKILL_ALIASES)
_SKILL_RE = re.compile(
    r"(?<![a-z0-9+#.])("
    + "|".join(re.escape(t) for t in sorted(_TERM_TO_CANON, key=len, reverse=True))
    + r")(?![a-z0-9+#])"
)

LIST_HEADER_WORDS = ("skill", "require", "prefer", "must", "nice to have", "bonus",
                     "tech", "tools", "stack", "knowledge", "familiar")
FILLER_PREFIXES = ("experience with ", "experience in ", "knowledge of ", "proficiency in ",
                   "familiarity with ", "understanding of ", "working knowledge of ",
                   "hands-on ", "strong ", "good ", "basic ")
_BAD_TOKEN = re.compile(r"degree|bachelor|master|diploma|ph\.?d|b\.?tech|m\.?tech|"
                        r"year|experience|salary|location|team")


def normalise_skill(skill: str) -> str:
    """Lowercase, trim punctuation, map aliases to the canonical name."""
    s = skill.lower().strip()
    s = re.sub(r"^[\s\-\*\u2022\u00b7]+|[\s\.\:;,]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    return SKILL_ALIASES.get(s, s)


def _scan_vocab(text_lower: str) -> set:
    return {_TERM_TO_CANON[m] for m in _SKILL_RE.findall(text_lower)}


def _valid_token(tok: str) -> bool:
    words = tok.split()
    return (1 <= len(words) <= 4 and len(tok) <= 30 and bool(re.search(r"[a-z]", tok))
            and not _BAD_TOKEN.search(tok))


def _extract_list_skills(line: str) -> set:
    """Pick skills from lines like 'Skills: a, b, c' (this is how UNSEEN skills are found)."""
    if ":" not in line:
        return set()
    header, body = line.split(":", 1)
    if not any(k in header.lower() for k in LIST_HEADER_WORDS):
        return set()
    found = set()
    for tok in re.split(r"[,;|\u2022]|\band\b|\bor\b", body.lower()):
        tok = tok.strip()
        changed = True
        while changed:
            changed = False
            for p in FILLER_PREFIXES:
                if tok.startswith(p):
                    tok, changed = tok[len(p):], True
        tok = normalise_skill(tok)
        if not tok:
            continue
        known = _scan_vocab(tok)
        if known:
            found |= known            # token contains a known skill: use that
        elif _valid_token(tok):
            found.add(tok)            # unseen skill, e.g. "dbt"
    return found


def extract_skills(text: str) -> set:
    """Known-vocabulary scan + list-section extraction. Never crashes on odd input."""
    if not isinstance(text, str) or not text.strip():
        return set()
    t = text.lower()
    skills = _scan_vocab(t)
    for line in t.splitlines():
        skills |= _extract_list_skills(line)
    return skills


# ---------------------------------------------------------------------------
# 2. Experience and education extraction
# ---------------------------------------------------------------------------
_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b")
_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|\u2013|to)\s*\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)\b")


def extract_resume_years(text: str) -> Optional[float]:
    """Years of experience, 0.0 for freshers, None if the resume doesn't say."""
    if not isinstance(text, str):
        return None
    t = text.lower()
    vals = [float(x) for x in _YEARS_RE.findall(t)]
    if vals:
        return max(vals)
    if re.search(r"\bfresher|\bentry[- ]level|\brecent graduate", t):
        return 0.0
    return None


def extract_jd_min_years(text: str) -> Optional[float]:
    """Minimum years required by the JD, 0.0 for freshers, None if not stated."""
    if not isinstance(text, str):
        return None
    t = text.lower()
    lows = [float(x) for x in _RANGE_RE.findall(t)]
    t = _RANGE_RE.sub(" ", t)
    vals = lows + [float(x) for x in _YEARS_RE.findall(t)]
    if vals:
        return min(vals)
    if re.search(r"fresher|entry[- ]level|no experience", t):
        return 0.0
    return None


_EDU_PATTERNS = [
    (4, r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctoral\b"),
    (3, r"(?<!scrum )\bmaster'?s?\b|\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bmca\b|\bm\.e\.|\bmba\b"),
    (2, r"\bbachelor'?s?\b|\bb\.?\s?tech\b|\bb\.?\s?sc\b|\bbca\b|\bb\.e\.|\bundergraduate\b"),
    (1, r"\bdiploma\b"),
]


def detect_education_levels(text: str) -> List[int]:
    """1=diploma, 2=bachelor, 3=master, 4=phd. Empty list = not mentioned."""
    if not isinstance(text, str):
        return []
    t = text.lower()
    return [lvl for lvl, pat in _EDU_PATTERNS if re.search(pat, t)]


EDU_NAMES = {1: "Diploma", 2: "Bachelor's", 3: "Master's", 4: "PhD"}

# ---------------------------------------------------------------------------
# 3. Parsing resumes and job descriptions
# ---------------------------------------------------------------------------
_PREF_MARK = re.compile(r"prefer|nice[- ]to[- ]have|bonus|good to have|desirable|optional|\bplus\b")
_REQ_MARK = re.compile(r"required|requirement|must|mandatory|essential|minimum")


def parse_resume(text: str) -> Dict:
    levels = detect_education_levels(text)
    return {"skills": extract_skills(text), "years": extract_resume_years(text),
            "edu_level": max(levels) if levels else None}


def parse_job_description(text: str) -> Dict:
    """Split JD skills into mandatory vs preferred using section headers."""
    text = text if isinstance(text, str) else ""
    mand, pref, unmarked = set(), set(), set()
    for line in text.splitlines():
        skills = extract_skills(line)
        if not skills:
            continue
        header = line.split(":", 1)[0] if ":" in line else line
        h = header.lower()
        is_pref, is_req = bool(_PREF_MARK.search(h)), bool(_REQ_MARK.search(h))
        if is_pref and not is_req:
            pref |= skills
        elif is_req and not is_pref:
            mand |= skills
        else:
            unmarked |= skills
    inferred = False
    if not mand:                       # JD has no "required" section: treat all skills as required
        mand, inferred = set(unmarked), True
    pref -= mand
    levels = detect_education_levels(text)
    return {"mandatory": mand, "preferred": pref, "mandatory_inferred": inferred,
            "min_years": extract_jd_min_years(text),
            "edu_level": min(levels) if levels else None}


def analyze_pair(resume_text: str, jd_text: str) -> Dict:
    """Everything we know about one resume / JD pair (JSON-friendly)."""
    jd, res = parse_job_description(jd_text), parse_resume(resume_text)
    rs = res["skills"]
    return {
        "jd_mandatory": sorted(jd["mandatory"]),
        "jd_preferred": sorted(jd["preferred"]),
        "resume_skills": sorted(rs),
        "matched_mandatory": sorted(jd["mandatory"] & rs),
        "missing_mandatory": sorted(jd["mandatory"] - rs),
        "matched_preferred": sorted(jd["preferred"] & rs),
        "mandatory_inferred": jd["mandatory_inferred"],
        "jd_min_years": jd["min_years"], "resume_years": res["years"],
        "jd_edu_level": jd["edu_level"], "resume_edu_level": res["edu_level"],
    }


# ---------------------------------------------------------------------------
# 4. Text cleaning (used only for TF-IDF)
# ---------------------------------------------------------------------------
def clean_text(text) -> str:
    """Lowercase, remove urls/emails, unify skill spellings, drop stop-words."""
    if not isinstance(text, str):          # missing value (NaN/None) -> empty text
        return ""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", t)

    def _join(m):                          # "machine learning" -> "machine_learning"
        canon = _TERM_TO_CANON[m.group(1)].replace("++", "pp").replace("#", "sharp")
        return re.sub(r"[^a-z0-9]+", "_", canon).strip("_")

    t = _SKILL_RE.sub(_join, t)
    t = re.sub(r"[^a-z0-9_\s]", " ", t)
    return " ".join(w for w in t.split() if w not in ENGLISH_STOP_WORDS)


# ---------------------------------------------------------------------------
# 5. Features for the ML models
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "mand_coverage", "n_mand_required", "n_mand_missing", "pref_coverage",
    "skill_jaccard", "n_resume_skills", "exp_known", "exp_gap", "years_required",
    "edu_known", "edu_req_present", "edu_gap", "tfidf_cosine",
]


def pair_features(a: Dict) -> Dict:
    mand, pref = set(a["jd_mandatory"]), set(a["jd_preferred"])
    rs = set(a["resume_skills"])
    jd_all = mand | pref
    union = rs | jd_all
    ry, jy = a["resume_years"], a["jd_min_years"]
    re_, je = a["resume_edu_level"], a["jd_edu_level"]
    return {
        "mand_coverage": len(mand & rs) / len(mand) if mand else 0.0,
        "n_mand_required": len(mand),
        "n_mand_missing": len(mand - rs),
        "pref_coverage": len(pref & rs) / len(pref) if pref else 0.0,
        "skill_jaccard": len(rs & jd_all) / len(union) if union else 0.0,
        "n_resume_skills": len(rs),
        "exp_known": int(ry is not None),
        "exp_gap": float(np.clip(ry - jy, -5, 5)) if (ry is not None and jy is not None) else 0.0,
        "years_required": float(jy) if jy is not None else 0.0,
        "edu_known": int(re_ is not None),
        "edu_req_present": int(je is not None),
        "edu_gap": float(np.clip(re_ - je, -3, 3)) if (re_ is not None and je is not None) else 0.0,
    }


class FeatureBuilder:
    """Fit the TF-IDF vectorizer on TRAINING text only, then transform any pairs."""

    def __init__(self, max_features: int = 3000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True)
        self.is_fitted = False

    def fit(self, resume_texts, jd_texts):
        docs = [clean_text(t) for t in list(resume_texts) + list(jd_texts)]
        self.vectorizer.fit(docs)
        self.is_fitted = True
        return self

    def transform(self, resume_texts, jd_texts) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("FeatureBuilder must be fitted before transform().")
        resumes, jds = list(resume_texts), list(jd_texts)
        xr = self.vectorizer.transform([clean_text(t) for t in resumes])
        xj = self.vectorizer.transform([clean_text(t) for t in jds])
        cos = np.asarray(xr.multiply(xj).sum(axis=1)).ravel()   # rows are L2-normalised
        rows = []
        for r, j, c in zip(resumes, jds, cos):
            f = pair_features(analyze_pair(r, j))
            f["tfidf_cosine"] = float(c)
            rows.append(f)
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 6. PDF reading (PyMuPDF)
# ---------------------------------------------------------------------------
def extract_text_from_pdf(source) -> str:
    """source = file path (str/Path) or raw bytes (e.g. a Streamlit upload)."""
    import fitz  # PyMuPDF
    doc = fitz.open(stream=bytes(source), filetype="pdf") if isinstance(source, (bytes, bytearray)) \
        else fitz.open(str(source))
    try:
        return "\n".join(page.get_text() for page in doc).strip()
    finally:
        doc.close()


if __name__ == "__main__":
    import json
    jd = ("Job Title: MLOps Engineer\nRequired skills: python, docker, dbt, kubernetes.\n"
          "Preferred skills: airflow.\nMinimum 2 years of experience required.\n"
          "Education: Bachelor's degree in a relevant field.")
    resume = ("Summary: Quick learner.\nSkills: Python, K8s, Docker, Airflow\n"
              "Experience: 3 years of professional experience.\nEducation: B.E. in Information Science")
    print(json.dumps(analyze_pair(resume, jd), indent=2))