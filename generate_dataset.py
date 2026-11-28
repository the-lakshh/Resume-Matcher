"""generate_dataset.py
Builds a SYNTHETIC resume / job-description dataset.
Run from the project root:  python generate_dataset.py
Labels come from a documented rule + 6% random label noise.
This data is NOT real hiring data.
"""
import random
from pathlib import Path
import pandas as pd

SEED = 42
N_JDS = 200
RESUMES_PER_JD = 6
LABEL_NOISE = 0.06
OUT_PATH = Path("data/raw/resume_jd_pairs.csv")

ROLES = {
    "Data Scientist": {
        "core": ["python", "machine learning", "statistics", "pandas", "scikit-learn", "sql"],
        "extra": ["tensorflow", "data visualization", "nlp", "feature engineering", "spark", "tableau"]},
    "ML Engineer": {
        "core": ["python", "machine learning", "tensorflow", "docker", "mlops", "scikit-learn"],
        "extra": ["pytorch", "kubernetes", "aws", "airflow", "mlflow", "fastapi"]},
    "Backend Developer": {
        "core": ["python", "django", "sql", "rest api", "postgresql", "git"],
        "extra": ["docker", "redis", "aws", "fastapi", "celery", "kubernetes"]},
    "Frontend Developer": {
        "core": ["javascript", "react", "html", "css", "typescript", "git"],
        "extra": ["redux", "webpack", "jest", "figma", "next.js", "tailwind"]},
    "DevOps Engineer": {
        "core": ["docker", "kubernetes", "linux", "jenkins", "terraform", "aws"],
        "extra": ["ansible", "prometheus", "grafana", "python", "git", "bash"]},
    "Data Analyst": {
        "core": ["sql", "excel", "tableau", "python", "statistics", "power bi"],
        "extra": ["pandas", "data visualization", "looker", "r", "etl", "google analytics"]},
    "Full Stack Developer": {
        "core": ["javascript", "react", "node.js", "sql", "git", "rest api"],
        "extra": ["mongodb", "typescript", "docker", "aws", "express", "postgresql"]},
    "QA Engineer": {
        "core": ["selenium", "test automation", "python", "sql", "jira", "git"],
        "extra": ["pytest", "jenkins", "postman", "api testing", "cypress", "docker"]},
}

# Different ways resumes write the same skill (tests skill normalisation later)
ALIASES = {
    "scikit-learn": ["sklearn"], "javascript": ["js"], "postgresql": ["postgres"],
    "kubernetes": ["k8s"], "machine learning": ["ml"], "tensorflow": ["tf"],
    "power bi": ["powerbi"], "rest api": ["restful apis"],
}

EDU_LEVELS = {"diploma": 1, "bachelor": 2, "master": 3, "phd": 4}
EDU_TEXT = {
    "diploma": ["Diploma in Computer Engineering"],
    "bachelor": ["B.Tech in Computer Science", "B.E. in Information Science", "BSc in Computer Science"],
    "master": ["M.Tech in Computer Science", "MSc in Data Science", "MCA"],
    "phd": ["PhD in Computer Science"],
}
JD_EDU_TEXT = {1: "Diploma or higher in a relevant field",
               2: "Bachelor's degree in a relevant field",
               3: "Master's degree in a relevant field"}
FILLERS = [
    "Motivated engineer who enjoys solving practical problems.",
    "Quick learner with strong teamwork and communication skills.",
    "Passionate about building reliable software.",
    "Detail-oriented and comfortable working in agile teams.",
    "Enjoys learning new tools and technologies.",
]


def mention(skill, rng):
    """Write a skill the way a real resume might (alias / capitalisation)."""
    if skill in ALIASES and rng.random() < 0.3:
        skill = rng.choice(ALIASES[skill])
    return skill.title() if rng.random() < 0.3 else skill


def make_jd(jd_id, rng):
    role = rng.choice(list(ROLES))
    mand = rng.sample(ROLES[role]["core"], rng.randint(3, 5))
    pref = rng.sample(ROLES[role]["extra"], rng.randint(2, 3))
    min_years = rng.choice([0, 1, 2, 3, 5])
    edu_req = rng.choices([0, 1, 2, 3], [0.15, 0.05, 0.6, 0.2])[0]
    lines = [f"Job Title: {role}", f"We are hiring a {role} to join our growing team.",
             f"Required skills: {', '.join(mand)}.",
             f"Preferred skills: {', '.join(pref)}."]
    lines.append(f"Minimum {min_years} years of experience required." if min_years > 0
                 else "Freshers are welcome to apply.")
    if edu_req:
        lines.append(f"Education: {JD_EDU_TEXT[edu_req]}.")
    lines.append("Responsibilities: design, build and maintain production systems with the team.")
    return {"jd_id": jd_id, "role": role, "mand": mand, "pref": pref,
            "min_years": min_years, "edu_req": edu_req, "text": "\n".join(lines)}


def make_resume(jd, rng):
    profile = rng.choices(["strong", "partial", "weak"], [0.35, 0.35, 0.30])[0]
    role = rng.choice([r for r in ROLES if r != jd["role"]]) if profile == "weak" else jd["role"]
    p_core, p_extra = {"strong": (0.9, 0.5), "partial": (0.5, 0.3), "weak": (0.7, 0.3)}[profile]
    skills = [s for s in ROLES[role]["core"] if rng.random() < p_core]
    skills += [s for s in ROLES[role]["extra"] if rng.random() < p_extra]
    if not skills:
        skills = [rng.choice(ROLES[role]["core"])]
    years = {"strong": rng.randint(2, 8), "partial": rng.randint(0, 5), "weak": rng.randint(0, 6)}[profile]
    edu = rng.choices(list(EDU_LEVELS), [0.05, 0.6, 0.3, 0.05])[0]

    years_known = rng.random() > 0.08      # 8% of resumes omit experience
    edu_known = rng.random() > 0.08        # 8% omit education

    shown = skills[:]
    rng.shuffle(shown)
    lines = [f"Summary: {rng.choice(FILLERS)}",
             f"Skills: {', '.join(mention(s, rng) for s in shown)}"]
    if years_known:
        lines.append(f"Experience: {years} years of professional experience." if years > 0
                     else "Experience: Fresher with academic project experience.")
    if edu_known:
        lines.append(f"Education: {rng.choice(EDU_TEXT[edu])}")
    return {"text": "\n".join(lines), "skills": set(skills),
            "years": years if years_known else None,
            "edu": EDU_LEVELS[edu] if edu_known else None}


def assign_label(jd, res, rng):
    """Rule-based ground truth. Missing info is NOT penalised: that component is skipped."""
    mand_cov = len(set(jd["mand"]) & res["skills"]) / len(jd["mand"])
    pref_cov = len(set(jd["pref"]) & res["skills"]) / len(jd["pref"])
    parts = [(0.55, mand_cov), (0.15, pref_cov)]
    if res["years"] is not None:
        need = jd["min_years"]
        exp = 1.0 if res["years"] >= need else max(0.0, 1 - (need - res["years"]) / need)
        parts.append((0.15, exp))
    if res["edu"] is not None and jd["edu_req"]:
        edu = 1.0 if res["edu"] >= jd["edu_req"] else (0.5 if res["edu"] == jd["edu_req"] - 1 else 0.0)
        parts.append((0.15, edu))
    score = sum(w * v for w, v in parts) / sum(w for w, _ in parts)

    if score >= 0.75 and mand_cov >= 0.75:
        label = "Suitable"
    elif score < 0.45 or mand_cov < 0.34:
        label = "Unsuitable"
    else:
        label = "Partially Suitable"

    noised = False
    if rng.random() < LABEL_NOISE:      # simulate inconsistent human labelling
        options = {"Suitable": ["Partially Suitable"], "Unsuitable": ["Partially Suitable"],
                   "Partially Suitable": ["Suitable", "Unsuitable"]}[label]
        label, noised = rng.choice(options), True
    return label, noised


def main():
    rng = random.Random(SEED)
    rows, pair_id = [], 0
    for jd_id in range(N_JDS):
        jd = make_jd(jd_id, rng)
        for _ in range(RESUMES_PER_JD):
            res = make_resume(jd, rng)
            label, noised = assign_label(jd, res, rng)
            rows.append({"pair_id": pair_id, "jd_id": jd_id, "jd_role": jd["role"],
                         "job_description": jd["text"], "resume_text": res["text"],
                         "label": label, "label_noised": noised})
            pair_id += 1
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["job_description", "resume_text"]).reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUT_PATH} (removed {before - len(df)} duplicates)")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()