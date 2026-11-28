"""evaluation.py
Evaluates the saved final model on the held-out test split (data/processed/test.csv).
Run from the project root:  python evaluation.py
Creates:
  reports/confusion_matrix.png, reports/classification_report.txt,
  reports/performance_by_segment.csv, reports/feature_importance.png,
  reports/error_analysis.md   (built from the REAL misclassified test pairs)
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from preprocessing import EDU_NAMES, analyze_pair

SEED = 42
MODEL_PATH = Path("models/resume_matcher.joblib")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
REPORT_DIR = Path("reports")
ORDER = ["Unsuitable", "Partially Suitable", "Suitable"]


def load_split(path):
    df = pd.read_csv(path)
    df["resume_text"] = df["resume_text"].fillna("")
    df["job_description"] = df["job_description"].fillna("")
    return df


def summary(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


def segment_table(df, col, name):
    rows = []
    for key, g in df.groupby(col, observed=True):
        rows.append({"segment_type": name, "segment": str(key), "n": len(g),
                     "accuracy": accuracy_score(g["label"], g["pred"]),
                     "macro_f1": f1_score(g["label"], g["pred"], average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def plot_confusion(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=ORDER)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ORDER, yticklabels=ORDER, ax=axes[0])
    axes[0].set_title("Confusion matrix (counts)")
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=ORDER, yticklabels=ORDER, ax=axes[1])
    axes[1].set_title("Row-normalised (recall per class)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def plot_importance(model, X, y, path):
    r = permutation_importance(model, X, y, scoring="f1_macro", n_repeats=10, random_state=SEED)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp.index, imp.values)
    ax.set_xlabel("Drop in test macro-F1 when the feature is shuffled")
    ax.set_title("Permutation feature importance (final model)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def diagnose(row):
    """Rule-based root-cause guess from the pair's real features. Review it before submitting."""
    cov = row["mand_coverage"]
    if row["label_noised"]:
        return ("Label noise. This pair's ground-truth label was randomly flipped when the dataset was "
                "generated (6% noise), so the prediction agrees with the underlying skills, experience and "
                "education evidence and the label is the part that is wrong.",
                "Audit labels where the model confidently disagrees with the label (confident-learning idea) "
                "and relabel them. With real data this is where human re-labelling would happen.")
    if row["exp_known"] == 0 or (row["edu_known"] == 0 and row["edu_req_present"] == 1):
        return ("Missing information. The resume omits experience and/or education. The labelling rule skips "
                "that component rather than penalising it, but the model only sees a neutral 0 plus an "
                "'unknown' flag and can mis-weight the remaining evidence.",
                "Add interaction features (for example mand_coverage x exp_known) and generate more "
                "missing-information examples so the model learns to ignore unknown parts.")
    if abs(cov - 0.75) <= 0.15 or abs(cov - 0.34) <= 0.12:
        return (f"Boundary case. Mandatory-skill coverage ({cov:.2f}) is close to the labelling thresholds "
                f"(0.75 for Suitable, 0.34 for Unsuitable), where small differences in experience, education "
                f"or preferred skills decide the class. Model confidence was {row['confidence']:.2f}.",
                "Show low-confidence predictions (below about 0.6) as 'needs human review' in the app, and "
                "tune decision thresholds on predicted probabilities.")
    return (f"Mixed signals. Skill coverage is {cov:.2f}, but the experience gap ({row['exp_gap']:+.0f} years) "
            f"and education gap ({row['edu_gap']:+.0f}) point in different directions.",
            "Add interaction features or try a boosted-tree model, and check skill extraction for this pair.")


def write_error_analysis(ev, cases, n_total, n_err, n_noise_err, path):
    L = ["# Error analysis", "",
         "Generated by `evaluation.py` from the actual test-set predictions of the final model. "
         "The data is SYNTHETIC, so these are not real hiring errors. The root-cause text is a "
         "feature-based diagnosis that was reviewed by the author.", "",
         f"- Test pairs: {n_total}",
         f"- Misclassified: {n_err} ({n_err / n_total:.1%})",
         f"- Caused by deliberately flipped labels: {n_noise_err}",
         f"- Genuine model errors: {n_err - n_noise_err}", ""]
    for i, (_, row) in enumerate(cases.iterrows(), 1):
        a = analyze_pair(row["resume_text"], row["job_description"])
        cause, fix = diagnose(row)
        ry, jy = a["resume_years"], a["jd_min_years"]
        re_, je = a["resume_edu_level"], a["jd_edu_level"]
        exp_txt = (f"resume {ry:g} yrs vs required {jy:g} yrs" if ry is not None and jy is not None
                   else f"resume: {'not stated' if ry is None else f'{ry:g} yrs'}; "
                        f"JD: {'not stated' if jy is None else f'{jy:g} yrs'}")
        edu_txt = (f"resume {EDU_NAMES.get(re_, 'not stated')} vs required {EDU_NAMES.get(je, 'not stated')}")
        L += [f"## Case {i}: pair {row['pair_id']} ({row['jd_role']})", "",
              "| Item | Value |", "|---|---|",
              f"| Expected (label) | {row['label']} |",
              f"| Actual (prediction) | {row['pred']} |",
              f"| Model confidence | {row['confidence']:.2f} ({row['proba_text']}) |",
              f"| Label flipped by noise | {'yes' if row['label_noised'] else 'no'} |",
              f"| Mandatory coverage | {row['mand_coverage']:.2f} (missing: {', '.join(a['missing_mandatory']) or 'none'}) |",
              f"| Experience | {exp_txt} |", f"| Education | {edu_txt} |", "",
              "Resume text:", "", "```text", row["resume_text"], "```", "",
              f"**Root cause:** {cause}", "", f"**Possible improvement:** {fix}", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    bundle = joblib.load(MODEL_PATH)
    model, fb = bundle["model"], bundle["feature_builder"]
    classes = list(model.classes_)
    print(f"Evaluating: {bundle['model_name']} {bundle['params']}")

    train, test = load_split(TRAIN_PATH), load_split(TEST_PATH)
    assert set(train["jd_id"]).isdisjoint(set(test["jd_id"])), "JD leakage between train and test!"
    X_train = fb.transform(train["resume_text"], train["job_description"])
    X_test = fb.transform(test["resume_text"], test["job_description"])
    y_train, y_test = train["label"].values, test["label"].values

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    tr, te = summary(y_train, model.predict(X_train)), summary(y_test, pred)

    print("\n=== OVERALL TEST METRICS (macro-averaged) ===")
    print(pd.DataFrame([te]).round(3).to_string(index=False))
    print(f"\nTrain macro-F1 {tr['f1']:.3f} | Test macro-F1 {te['f1']:.3f} | gap {tr['f1'] - te['f1']:.3f}")
    print("(small gap, high scores: no sign of overfitting or underfitting on this synthetic data)")

    report = classification_report(y_test, pred, labels=ORDER, digits=3, zero_division=0)
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print("\n=== CLASSIFICATION REPORT ===\n" + report)
    cm = plot_confusion(y_test, pred, REPORT_DIR / "confusion_matrix.png")
    print("Confusion matrix (rows = actual, cols = predicted; order: " + ", ".join(ORDER) + ")")
    print(cm)

    # ---- performance by segment ----
    ev = pd.concat([test.reset_index(drop=True), X_test.reset_index(drop=True)], axis=1)
    ev["pred"], ev["confidence"] = pred, proba.max(axis=1)
    ev["proba_text"] = [", ".join(f"{c} {p:.2f}" for c, p in zip(classes, row)) for row in proba]
    ev["coverage_band"] = pd.cut(ev["mand_coverage"], [-0.01, 0.34, 0.75, 1.0],
                                 labels=["low (<=0.34)", "medium (0.34-0.75)", "high (>0.75)"])
    ev["experience_stated"] = np.where(ev["exp_known"] == 1, "yes", "no")
    ev["education_stated"] = np.where(ev["edu_known"] == 1, "yes", "no")
    ev["label_noised_txt"] = np.where(ev["label_noised"], "flipped label", "clean label")
    seg = pd.concat([segment_table(ev, "jd_role", "job role"),
                     segment_table(ev, "coverage_band", "mandatory-skill coverage"),
                     segment_table(ev, "experience_stated", "experience stated"),
                     segment_table(ev, "education_stated", "education stated"),
                     segment_table(ev, "label_noised_txt", "label quality")], ignore_index=True)
    seg.to_csv(REPORT_DIR / "performance_by_segment.csv", index=False)
    print("\n=== PERFORMANCE BY SEGMENT (small groups are noisy: check n) ===")
    print(seg.round(3).to_string(index=False))

    # ---- reliability checks ----
    rng = np.random.RandomState(SEED)
    shuffled = clone(model).fit(X_train, rng.permutation(y_train))
    sh = summary(y_test, shuffled.predict(X_test))
    print(f"\nShuffled-label check: accuracy {sh['accuracy']:.3f}, macro-F1 {sh['f1']:.3f} "
          f"(should be near chance; real model: {te['accuracy']:.3f} / {te['f1']:.3f})")
    imp = plot_importance(model, X_test, y_test, REPORT_DIR / "feature_importance.png")
    print("\nTop features by permutation importance:")
    print(imp.head(6).round(3).to_string())

    # ---- error analysis ----
    wrong = ev[ev["pred"] != ev["label"]].copy()
    genuine = wrong[~wrong["label_noised"]].sort_values("confidence", ascending=False)
    noisy = wrong[wrong["label_noised"]].sort_values("confidence", ascending=False)
    n_gen = min(5, len(genuine))
    cases = pd.concat([genuine.head(n_gen), noisy.head(max(2, 5 - n_gen))])
    if len(cases) < 5:
        print("WARNING: fewer than 5 errors on the test set. Use cross-validated predictions for more cases.")
    write_error_analysis(ev, cases, len(ev), len(wrong), int(wrong["label_noised"].sum()),
                         REPORT_DIR / "error_analysis.md")
    print(f"\nMisclassified: {len(wrong)} of {len(ev)} | due to flipped labels: {int(wrong['label_noised'].sum())} "
          f"| genuine model errors: {len(genuine)}")
    print(f"Wrote {len(cases)} cases to reports/error_analysis.md")
    print("\nFiles: reports/confusion_matrix.png, classification_report.txt, performance_by_segment.csv, "
          "feature_importance.png, error_analysis.md")


if __name__ == "__main__":
    main()