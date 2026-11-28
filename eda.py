"""eda.py - Exploratory data analysis.  Run from the project root:  python eda.py
Creates reports/visualizations/*.png and reports/eda_findings.md.
Every number in the findings is computed from data/raw/resume_jd_pairs.csv (SYNTHETIC data).
"""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats

from preprocessing import EDU_NAMES, analyze_pair, pair_features

DATA = Path("data/raw/resume_jd_pairs.csv")
OUT = Path("reports/visualizations")
FINDINGS = Path("reports/eda_findings.md")
ORDER = ["Unsuitable", "Partially Suitable", "Suitable"]
FEATURES = ["mand_coverage", "n_mand_required", "n_mand_missing", "pref_coverage", "skill_jaccard",
            "n_resume_skills", "exp_known", "exp_gap", "years_required", "edu_known", "edu_req_present", "edu_gap"]
sns.set_theme(style="whitegrid")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def edu_name(v):
    return EDU_NAMES.get(int(v), "Not stated") if pd.notna(v) else "Not stated"


def build_frame():
    df = pd.read_csv(DATA)
    df["resume_text"] = df["resume_text"].fillna("")
    df["job_description"] = df["job_description"].fillna("")
    rows, res_skills, jd_skills = [], [], []
    for resume, jd in zip(df["resume_text"], df["job_description"]):
        a = analyze_pair(resume, jd)
        f = pair_features(a)
        f.update(resume_years=a["resume_years"], jd_min_years=a["jd_min_years"],
                 resume_edu=a["resume_edu_level"], jd_edu=a["jd_edu_level"])
        rows.append(f)
        res_skills.append(a["resume_skills"])
        jd_skills.append(a["jd_mandatory"])
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["label_ord"] = out["label"].map({l: i for i, l in enumerate(ORDER)})
    out["label_quality"] = out["label_noised"].map({True: "flipped label", False: "clean label"})
    out["resume_chars"] = out["resume_text"].str.len()
    out["jd_chars"] = out["job_description"].str.len()
    return out, res_skills, jd_skills


def make_figures(df, res_skills, jd_skills):
    # 1 label distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="label", order=ORDER, ax=ax)
    ax.bar_label(ax.containers[0])
    ax.set_title("Suitability label distribution")
    ax.set_xlabel("")
    save(fig, "01_label_distribution.png")

    # 2 skill frequency
    uniq_jd = df.drop_duplicates("jd_id").index
    res_c = Counter(s for sk in res_skills for s in set(sk))
    jd_c = Counter(s for i in uniq_jd for s in set(jd_skills[i]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, counter, title in ((axes[0], res_c, "Top 15 skills in resumes (count of resumes)"),
                               (axes[1], jd_c, "Top 15 mandatory skills in job descriptions (count of JDs)")):
        s = pd.Series(dict(counter.most_common(15))).sort_values()
        ax.barh(s.index, s.values)
        ax.set_title(title, fontsize=10)
    save(fig, "02_skill_frequency.png")

    # 3 experience
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["resume_years"].dropna(), bins=range(0, 10), ax=axes[0])
    axes[0].set_title(f"Resume years of experience (stated in {df['resume_years'].notna().mean():.0%} of resumes)")
    axes[0].set_xlabel("years")
    jd_years = df.drop_duplicates("jd_id")["jd_min_years"].dropna()
    sns.countplot(x=jd_years.astype(int), ax=axes[1])
    axes[1].set_title("Minimum years required by job descriptions")
    axes[1].set_xlabel("years (0 = freshers welcome)")
    save(fig, "03_experience_distribution.png")

    # 4 education
    cats = ["Not stated", "Diploma", "Bachelor's", "Master's", "PhD"]
    res_edu = df["resume_edu"].map(edu_name).value_counts().reindex(cats, fill_value=0)
    jd_edu = df.drop_duplicates("jd_id")["jd_edu"].map(edu_name).value_counts().reindex(cats, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(cats, res_edu.values)
    axes[0].set_title("Education level found in resumes")
    axes[1].bar(cats, jd_edu.values)
    axes[1].set_title("Education level required by job descriptions")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    save(fig, "04_education_distribution.png")

    # 5 mandatory coverage by label
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="label", y="mand_coverage", order=ORDER, ax=ax)
    ax.set_title("Mandatory-skill coverage by suitability label")
    ax.set_xlabel("")
    save(fig, "05_coverage_by_label.png")

    # 6 label share by role
    share = pd.crosstab(df["jd_role"], df["label"], normalize="index")[ORDER] * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    share.plot(kind="barh", stacked=True, ax=ax)
    ax.set_xlabel("% of pairs")
    ax.set_ylabel("")
    ax.set_title("Label shares by job role")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "06_label_by_role.png")

    # 7 correlation heatmap
    corr = df[FEATURES + ["label_ord"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Spearman correlation between features and label (0=Unsuitable, 2=Suitable)")
    save(fig, "07_correlation_heatmap.png")

    # 8 text lengths
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["resume_chars"], bins=30, ax=axes[0])
    axes[0].set_title("Resume length (characters)")
    sns.histplot(df.drop_duplicates("jd_id")["jd_chars"], bins=30, ax=axes[1])
    axes[1].set_title("Job description length (characters)")
    save(fig, "08_text_lengths.png")

    # 9 anomaly: label noise
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="label", y="mand_coverage", hue="label_quality", order=ORDER, ax=ax)
    ax.set_title("Flipped labels contradict the skill evidence")
    ax.set_xlabel("")
    save(fig, "09_label_noise_anomaly.png")
    return res_c


def write_findings(df, res_c):
    n = len(df)
    lab = df["label"].value_counts()
    pct = {l: lab.get(l, 0) / n * 100 for l in ORDER}
    maj = lab.idxmax()
    means = df.groupby("label")["mand_coverage"].mean()
    H, p_kw = stats.kruskal(*[df.loc[df["label"] == l, "mand_coverage"] for l in ORDER])
    exp_unk, edu_unk = 1 - df["exp_known"].mean(), 1 - df["edu_known"].mean()
    uns_by_exp = df.groupby("exp_known")["label"].apply(lambda s: (s == "Unsuitable").mean())
    chi_p = stats.chi2_contingency(pd.crosstab(df["exp_known"], df["label"]))[1]
    top_skill, top_cnt = res_c.most_common(1)[0]
    role_suit = df.groupby("jd_role")["label"].apply(lambda s: (s == "Suitable").mean()) * 100
    role_n = df["jd_role"].value_counts()
    ok = df["resume_years"].notna() & df["jd_min_years"].notna()
    rho, p_rho = stats.spearmanr(df.loc[ok, "exp_gap"], df.loc[ok, "mand_coverage"])
    flipped = df["label_noised"].mean() * 100
    odd = df[(df["label"] == "Unsuitable") & (df["mand_coverage"] >= 0.75)]
    odd2 = df[(df["label"] == "Suitable") & (df["mand_coverage"] < 0.5)]

    L = ["# Exploratory data analysis", "",
         "Data: SYNTHETIC resume / job-description pairs from `generate_dataset.py`. Every number below was computed "
         "from `data/raw/resume_jd_pairs.csv` by `eda.py`. Findings describe this synthetic data and say nothing "
         "about real hiring.", "", "## Figures (what each one shows)", "",
         "| File | What it shows |", "|---|---|",
         "| 01_label_distribution.png | How many pairs fall in each suitability class (class balance) |",
         "| 02_skill_frequency.png | Which skills appear most in resumes and in required skills of job descriptions |",
         "| 03_experience_distribution.png | Years of experience stated in resumes and minimum years asked by job descriptions |",
         "| 04_education_distribution.png | Education levels in resumes (including 'not stated') and required by job descriptions |",
         "| 05_coverage_by_label.png | How mandatory-skill coverage differs between the three labels |",
         "| 06_label_by_role.png | Label shares per job role |",
         "| 07_correlation_heatmap.png | Rank correlations among features and with the label |",
         "| 08_text_lengths.png | Length distribution of resumes and job descriptions |",
         "| 09_label_noise_anomaly.png | Clean vs flipped labels against skill coverage: a misleading relationship caused by label noise |",
         "", "## Findings", ""]
    L += [f"**1. Class balance.** Of {n} pairs, {pct['Suitable']:.1f}% are Suitable, "
          f"{pct['Partially Suitable']:.1f}% Partially Suitable and {pct['Unsuitable']:.1f}% Unsuitable. "
          f"Always predicting '{maj}' would be right {lab.max() / n:.1%} of the time, so accuracy must be compared "
          "with that baseline and macro-F1 is used for model selection. (Figure 01)", "",
          f"**2. Mandatory-skill coverage separates the labels.** Mean coverage is {means['Unsuitable']:.2f} "
          f"(Unsuitable), {means['Partially Suitable']:.2f} (Partially Suitable) and {means['Suitable']:.2f} "
          f"(Suitable); Kruskal-Wallis p = {p_kw:.2g}. This is expected because the labelling rule uses coverage "
          "directly, so a strong result here is not evidence about real hiring. (Figure 05)", "",
          f"**3. Missing information is common and must not be read as a mismatch.** {exp_unk:.1%} of resumes state no "
          f"experience and {edu_unk:.1%} state no education. Unsuitable share is {uns_by_exp.get(0, float('nan')):.1%} "
          f"when experience is missing vs {uns_by_exp.get(1, float('nan')):.1%} when stated "
          f"(chi-square p = {chi_p:.2g}). The labelling rule skips missing parts instead of penalising them. "
          "(Figures 03, 04)", "",
          f"**4. Skills are concentrated.** {len(res_c)} distinct skills appear in resumes; the most common, "
          f"'{top_skill}', appears in {top_cnt / n:.1%} of resumes. Frequent skills carry little signal on their "
          "own, which is why mandatory coverage matters more than raw skill counts. (Figure 02)", "",
          f"**5. Role differences are small sampling effects.** The Suitable share ranges from {role_suit.min():.1f}% "
          f"({role_suit.idxmin()}, n={role_n[role_suit.idxmin()]}) to {role_suit.max():.1f}% "
          f"({role_suit.idxmax()}, n={role_n[role_suit.idxmax()]}). All roles were generated by the same procedure, "
          "so these gaps reflect random variation and group size, not real role difficulty. (Figure 06)", "",
          f"**6. Experience and skills are only weakly linked.** Spearman correlation between experience gap and "
          f"mandatory coverage is {rho:.2f} (p = {p_rho:.2g}, n = {int(ok.sum())}). In this data the link comes only "
          "through the strong/partial/weak profiles used to generate resumes; real resumes would behave differently. "
          "(Figure 07)", "",
          f"**7. Anomaly: label noise creates contradictory rows.** {flipped:.1f}% of labels were flipped on purpose. "
          f"{len(odd)} pairs are labelled Unsuitable although mandatory coverage is at least 0.75 "
          f"({int(odd['label_noised'].sum())} of them flipped), and {len(odd2)} are labelled Suitable with coverage "
          f"below 0.5 ({int(odd2['label_noised'].sum())} flipped). Models cannot be expected to match flipped labels, "
          "which caps achievable accuracy. (Figure 09)", "",
          f"**8. Leakage risk from repeated job descriptions.** The {n} pairs use {df['jd_id'].nunique()} distinct "
          f"job descriptions ({n / df['jd_id'].nunique():.1f} resumes each) and {df['resume_text'].nunique()} distinct "
          "resume texts. A random split would put the same job description in both train and test, so "
          "`train.py` splits by `jd_id`. (Figure 08 shows text lengths)", ""]
    FINDINGS.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    df, res_skills, jd_skills = build_frame()
    res_c = make_figures(df, res_skills, jd_skills)
    write_findings(df, res_c)
    print(f"\nSaved 9 figures to {OUT} and findings to {FINDINGS}")


if __name__ == "__main__":
    main()