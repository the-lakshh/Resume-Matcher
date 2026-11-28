"""train.py
Trains 2 baselines + 3 ML models, compares them, saves the best model.
Run from the project root:  python train.py

Validation design (no leakage):
  * Split by job description (jd_id): the same JD never appears in both train and test.
  * TF-IDF is fitted ONLY on training text (inside every CV fold too).
  * Model choice uses cross-validation on the training part only.
  * The test set is used once, after the choice, for reporting.
"""
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import FEATURE_COLUMNS, FeatureBuilder, analyze_pair, clean_text, pair_features

SEED = 42
DATA_PATH = Path("data/raw/resume_jd_pairs.csv")
MODEL_PATH = Path("models/resume_matcher.joblib")
REPORT_DIR = Path("reports")
PROCESSED_DIR = Path("data/processed")

MODEL_GRIDS = {
    "Logistic Regression": {"C": [0.1, 1, 10]},
    "SVM (RBF)": {"C": [0.5, 1, 5, 10], "gamma": ["scale", 0.1]},
    "Random Forest": {"n_estimators": [200], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]},
}


def make_model(name, params, probability=False):
    if name == "Logistic Regression":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced", **params))
    if name == "SVM (RBF)":
        return make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", class_weight="balanced", probability=probability,
                                 random_state=SEED, **params))
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, **params)
    raise ValueError(name)


class RuleBaseline:
    """Simple rule using only mandatory-skill coverage (no learning)."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        c = X["mand_coverage"].values
        return np.where(c >= 0.75, "Suitable", np.where(c < 0.4, "Unsuitable", "Partially Suitable"))


# ----------------------------- data and features -----------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["resume_text"] = df["resume_text"].fillna("")
    df["job_description"] = df["job_description"].fillna("")
    df = df.dropna(subset=["label"])
    df = df.drop_duplicates(subset=["job_description", "resume_text"]).reset_index(drop=True)
    return df


def precompute(df):
    """Per-pair features that need no fitting (done once), plus cleaned text for TF-IDF."""
    base = pd.DataFrame([pair_features(analyze_pair(r, j))
                         for r, j in zip(df["resume_text"], df["job_description"])])
    res_clean = np.array([clean_text(t) for t in df["resume_text"]], dtype=object)
    jd_clean = np.array([clean_text(t) for t in df["job_description"]], dtype=object)
    return base, res_clean, jd_clean


def fit_tfidf(res_clean, jd_clean, idx):
    fb = FeatureBuilder()
    fb.vectorizer.fit(list(res_clean[idx]) + list(jd_clean[idx]))   # TRAINING rows only
    fb.is_fitted = True
    return fb


def make_X(fb, base, res_clean, jd_clean, idx):
    xr = fb.vectorizer.transform(res_clean[idx])
    xj = fb.vectorizer.transform(jd_clean[idx])
    X = base.iloc[idx].reset_index(drop=True).copy()
    X["tfidf_cosine"] = np.asarray(xr.multiply(xj).sum(axis=1)).ravel()
    return X[FEATURE_COLUMNS]


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


# ----------------------------- cross-validation -----------------------------
def cv_scores(factory, folds):
    s = []
    for Xtr, ytr, Xva, yva in folds:
        m = factory()
        m.fit(Xtr, ytr)
        s.append(f1_score(yva, m.predict(Xva), average="macro"))
    return float(np.mean(s)), float(np.std(s))


def tune(name, folds):
    best = None
    for params in ParameterGrid(MODEL_GRIDS[name]):
        mean, std = cv_scores(lambda p=params: make_model(name, p), folds)
        if best is None or mean > best[1]:
            best = (params, mean, std)
    return best


def plot_comparison(res, path):
    x, w = np.arange(len(res)), 0.27
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w, res["cv_f1"], w, yerr=res["cv_f1_std"], capsize=3, label="CV macro-F1 (train folds)")
    ax.bar(x, res["test_f1"], w, label="Test macro-F1")
    ax.bar(x + w, res["test_accuracy"], w, label="Test accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(res["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison (synthetic data, grouped split by job description)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    REPORT_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_data()
    print(f"Loaded {len(df)} pairs from {df['jd_id'].nunique()} job descriptions")
    base, res_clean, jd_clean = precompute(df)
    y, groups = df["label"].values, df["jd_id"].values

    # ---- grouped train/test split ----
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                               .split(df, y, groups))
    assert set(groups[train_idx]).isdisjoint(groups[test_idx]), "JD leakage!"
    jd_overlap = set(df["job_description"].iloc[train_idx]) & set(df["job_description"].iloc[test_idx])
    resume_overlap = set(df["resume_text"].iloc[train_idx]) & set(df["resume_text"].iloc[test_idx])
    print(f"Train {len(train_idx)} | Test {len(test_idx)} | shared JD ids: 0 | "
          f"identical JD texts: {len(jd_overlap)} | identical resume texts: {len(resume_overlap)}")
    print("Train labels:", dict(pd.Series(y[train_idx]).value_counts()))
    print("Test labels: ", dict(pd.Series(y[test_idx]).value_counts()))

    # ---- CV folds (TF-IDF fitted per fold on that fold's training rows) ----
    folds = []
    for tr, va in GroupKFold(n_splits=5).split(train_idx, y[train_idx], groups[train_idx]):
        tr_idx, va_idx = train_idx[tr], train_idx[va]
        fb = fit_tfidf(res_clean, jd_clean, tr_idx)
        folds.append((make_X(fb, base, res_clean, jd_clean, tr_idx), y[tr_idx],
                      make_X(fb, base, res_clean, jd_clean, va_idx), y[va_idx]))

    # ---- tune the three ML models ----
    tuned = {}
    for name in MODEL_GRIDS:
        params, mean, std = tune(name, folds)
        tuned[name] = (params, mean, std)
        print(f"Tuned {name:20s} best params {params}  CV macro-F1 {mean:.3f} +/- {std:.3f}")

    # ---- final fit on the full training part; one evaluation on the test part ----
    fb_final = fit_tfidf(res_clean, jd_clean, train_idx)
    X_train = make_X(fb_final, base, res_clean, jd_clean, train_idx)
    X_test = make_X(fb_final, base, res_clean, jd_clean, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    clean_mask = ~df["label_noised"].values[test_idx].astype(bool)   # rows whose label was not flipped

    entries = [("Baseline: majority class", lambda: DummyClassifier(strategy="most_frequent"), {}, None),
               ("Baseline: skill-coverage rule", lambda: RuleBaseline(), {}, None)]
    for name, (params, mean, std) in tuned.items():
        entries.append((name, (lambda n=name, p=params: make_model(n, p, probability=True)), params, (mean, std)))

    rows, fitted = [], {}
    for name, factory, params, cv in entries:
        cv_mean, cv_std = cv if cv else cv_scores(factory, folds)
        m = factory()
        m.fit(X_train, y_train)
        fitted[name] = m
        tr, te = metrics(y_train, m.predict(X_train)), metrics(y_test, m.predict(X_test))
        pred_test = m.predict(X_test)
        rows.append({"model": name, "cv_f1": cv_mean, "cv_f1_std": cv_std, "train_f1": tr["f1"],
                     "test_accuracy": te["accuracy"], "test_precision": te["precision"],
                     "test_recall": te["recall"], "test_f1": te["f1"],
                     "test_acc_clean_labels": accuracy_score(y_test[clean_mask], pred_test[clean_mask]),
                     "params": json.dumps(params)})
    res = pd.DataFrame(rows)

    # ---- choose the final model by CV macro-F1 (not accuracy, not test) ----
    ml = res[~res["model"].str.startswith("Baseline")].sort_values(["cv_f1", "cv_f1_std"], ascending=[False, True])
    best_name = ml.iloc[0]["model"]
    rule_cv = res.loc[res["model"] == "Baseline: skill-coverage rule", "cv_f1"].iloc[0]

    pd.set_option("display.width", 200)
    show = res.drop(columns=["params"]).round(3)
    print("\n=== MODEL COMPARISON ===")
    print(show.to_string(index=False))
    print(f"\nSelected model: {best_name} (highest CV macro-F1)")
    if ml.iloc[0]["cv_f1"] <= rule_cv + 0.01:
        print("NOTE: the ML model is NOT clearly better than the simple rule baseline. Say this honestly in the README.")
    gap = ml.iloc[0]["train_f1"] - ml.iloc[0]["cv_f1"]
    print(f"Train vs CV macro-F1 gap for the selected model: {gap:.3f} (large gap suggests overfitting)")

    # ---- save everything ----
    res.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    plot_comparison(res, REPORT_DIR / "model_comparison.png")
    df.iloc[train_idx].to_csv(PROCESSED_DIR / "train.csv", index=False)
    df.iloc[test_idx].to_csv(PROCESSED_DIR / "test.csv", index=False)
    joblib.dump({"model": fitted[best_name], "feature_builder": fb_final, "model_name": best_name,
                 "params": tuned[best_name][0], "feature_columns": FEATURE_COLUMNS,
                 "feature_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in FEATURE_COLUMNS},
                 "classes": list(fitted[best_name].classes_),
                 "trained_at": datetime.now().isoformat(timespec="seconds")}, MODEL_PATH)

    log = res.copy()
    log.insert(0, "timestamp", datetime.now().isoformat(timespec="seconds"))
    log["selected"] = log["model"] == best_name
    log_path = REPORT_DIR / "experiment_log.csv"
    log.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    print(f"\nSaved: {MODEL_PATH}, reports/model_comparison.csv/.png, reports/experiment_log.csv, "
          f"data/processed/train.csv + test.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()