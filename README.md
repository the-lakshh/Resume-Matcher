# Resume Matcher

AI-powered resume to job-description matching and candidate suitability prediction. Built for the AI/ML Internship, Round 1 technical assignment.

**Live demo:** add the Streamlit link here after deployment

> **Read this first.** The model is trained on a **synthetic** dataset whose labels come from a documented rule plus deliberate label noise. Every metric below measures how well the model reproduces that rule on held-out synthetic data. The metrics are **not** evidence of real-world hiring accuracy, and the output must never be used as an automated hiring decision.

## 1. What it does

`predict(resume, job_description)` takes a resume (pasted text or PDF) and a job description and returns a JSON-serialisable dictionary:

| Key | Meaning |
|---|---|
| `match_score` | 0 to 100, or `None` when the input is unusable |
| `suitability` | `Suitable`, `Partially Suitable`, `Unsuitable`, or `Insufficient Information` (only for empty or unreadable input) |
| `matched_skills` | Skills found in the resume that the job description asks for |
| `missing_mandatory_skills` | Required skills not found in the resume |
| `experience_assessment` | `status` (`meets`, `below`, `unknown`, `not_required`) plus a plain-language `detail` |
| `qualification_assessment` | Same structure for education level |
| `explanation` | Plain-language explanation of the prediction, including its limits |
| `confidence`, `class_probabilities` | Model confidence and per-class probabilities |
| `score_breakdown` | Percentage per area (mandatory skills, preferred skills, experience, education) and an evidence score |
| `warnings`, `needs_human_review` | Reasons for caution |
| `feature_values`, `score_method` | The features the model saw and how the score is computed |

Missing information is reported as **unknown**, never as a confirmed mismatch.

```python
from predict import predict
result = predict("Skills: Python, SQL\nExperience: 2 years", "Required skills: python, sql, docker.")
print(result["suitability"], result["match_score"], result["missing_mandatory_skills"])
```

## 2. Results at a glance

Held-out test set: 240 pairs, split by job description (no job description appears in both train and test). Macro-averaged metrics.

| Model | CV macro-F1 | Train macro-F1 | Test accuracy | Precision | Recall | F1 | Accuracy on unflipped labels |
|---|---|---|---|---|---|---|---|
| Baseline: majority class | 0.183 | 0.183 | 0.392 | 0.131 | 0.333 | 0.188 | 0.403 |
| Baseline: skill-coverage rule | 0.834 | 0.835 | 0.875 | 0.871 | 0.878 | 0.867 | 0.929 |
| Logistic Regression | 0.881 | 0.899 | 0.921 | 0.916 | 0.916 | 0.916 | 0.973 |
| **SVM (RBF), selected** | **0.903** | 0.928 | 0.917 | 0.912 | 0.917 | 0.914 | 0.973 |
| Random Forest | 0.898 | 1.000 | 0.896 | 0.890 | 0.896 | 0.892 | 0.951 |

- The final model was chosen by **cross-validated macro-F1 on the training part only**, before looking at the test set. SVM and Logistic Regression are practically tied on the test set (240 rows, so 1 to 2 points is noise).
- Random Forest overfits: train F1 1.000 versus CV 0.898.
- About 6% of labels were flipped on purpose, so about 94% is the best accuracy any honest model can reach on the noisy labels. 98% on this data would be a red flag for leakage.

Per-class report for the selected model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Unsuitable | 0.948 | 0.968 | 0.958 | 94 |
| Partially Suitable | 0.911 | 0.847 | 0.878 | 85 |
| Suitable | 0.877 | 0.934 | 0.905 | 61 |

Confusion matrix (rows = actual, columns = predicted; order Unsuitable, Partially Suitable, Suitable):

```
[[91  3  0]
 [ 5 72  8]
 [ 0  4 57]]
```

No Suitable and Unsuitable pairs were swapped; all 20 errors are between neighbouring classes. Figures: `reports/confusion_matrix.png`, `reports/model_comparison.png`.

## 3. Quick start (Windows PowerShell)

```powershell
git clone https://github.com/the-lakshh/Resume-Matcher.git
cd Resume-Matcher
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The repository already contains the trained model and reports, so the app runs right after installation. To reproduce everything from scratch:

```powershell
python generate_dataset.py   # builds data/raw/resume_jd_pairs.csv (seed 42)
python train.py              # trains and compares models, saves models/resume_matcher.joblib
python evaluation.py         # metrics, confusion matrix, error analysis
python eda.py                # figures and findings
python predict.py            # demo and self-check of predict()
```

Package versions are pinned in `requirements.txt`. Use the same scikit-learn version when loading the saved model.

## 4. Project structure

```
CampusPe-Resume-Matcher/
├── app.py                  Streamlit interface (evaluate, performance, limits)
├── predict.py              predict(resume, job_description) and PDF helper, independent of Streamlit
├── preprocessing.py        text cleaning, skill/experience/education extraction, feature building, PDF reading
├── train.py                grouped split, baselines, 3 models, tuning, selection, experiment log
├── evaluation.py           test metrics, confusion matrix, segment analysis, reliability checks, error analysis
├── eda.py                  exploratory data analysis (replaces notebooks/EDA.ipynb)
├── generate_dataset.py     synthetic dataset generator
├── data/raw/               resume_jd_pairs.csv (synthetic), sample_resume.pdf
├── data/processed/         train.csv, test.csv (fixed split)
├── models/                 resume_matcher.joblib
├── reports/                model_comparison.csv/.png, confusion_matrix.png, classification_report.txt,
│                           performance_by_segment.csv, feature_importance.png, experiment_log.csv,
│                           error_analysis.md, eda_findings.md, visualizations/
├── requirements.txt
└── README.md
```

## 5. How it works

1. **Parse.** Skills come from a vocabulary of about 80 skills with aliases (for example `sklearn` to `scikit-learn`, `k8s` to `kubernetes`), plus a list-section parser for lines such as `Skills: a, b, c` and `Required skills: ...`. The list parser also finds skills that are not in the vocabulary (for example `dbt`). Years of experience and education level (diploma, bachelor, master, PhD) are found with regular expressions. The job description is split into required and preferred skills by its line headers. If no line is marked as required, all listed skills are treated as mandatory and a warning is shown.
2. **Features (13).** Mandatory coverage, number of required and missing mandatory skills, preferred coverage, skill Jaccard overlap, number of resume skills, experience known flag, experience gap, years required, education known flag, education requirement present, education gap, and TF-IDF cosine similarity.
3. **Model.** Standardised features go to an SVM with an RBF kernel (`C=1`, `gamma="scale"`, balanced class weights), chosen among Logistic Regression, SVM and Random Forest.
4. **Score.** `match_score = 100 x (0.5 x P(Partially Suitable) + 1.0 x P(Suitable))`, using the model's class probabilities. A separate **evidence score** is computed directly from the extracted facts with fixed weights (mandatory skills 55%, preferred 15%, experience 15%, education 15%; unknown parts are left out, not counted as failures). A gap of more than 40 points between the two triggers a warning.
5. **Safeguards.** Empty or too-short input returns `Insufficient Information`. A job description with no recognisable skills returns `Insufficient Information`. Features outside the range seen in training are capped, with a warning, so the SVM never extrapolates. A job description with no preferred skills is treated as neutral. A missing skill that is close to a resume skill (possible spelling variant) is flagged. Low confidence (below 0.6) sets `needs_human_review`.

Text for TF-IDF is lowercased, stripped of URLs and e-mails, has multi-word skills joined (`machine learning` to `machine_learning`), and has stop-words removed. TF-IDF (1 to 2 grams, at most 3000 features) is fitted on training text only.

## 6. Dataset

**Source.** Synthetic, generated by `generate_dataset.py` with seed 42: 200 job descriptions across 8 roles (Data Scientist, ML Engineer, Backend, Frontend, DevOps, Data Analyst, Full Stack, QA), 6 resumes per job description, 1,200 pairs before duplicate removal. No third-party data was used, so no external licence applies.

**Why synthetic.** CampusPe provides no data, and no public dataset with resume and job-description pairs and suitability labels was verified as usable with a documented licence and documented label method. A candidate real dataset is described under Future work.

**Resume generation.** Each resume is "strong" (35%), "partial" (35%) or "weak" (30%, taken from a different role) and draws skills from role-specific pools. Skills are sometimes written as aliases or in different capitalisation. Education levels: diploma 5%, bachelor 60%, master 30%, PhD 5%. 8% of resumes omit experience and 8% omit education.

**Ground-truth labels.** A weighted score is computed from mandatory-skill coverage (0.55), preferred-skill coverage (0.15), experience (0.15, only if the resume states years) and education (0.15, only if both sides state it), renormalised over the available parts. Missing information is **skipped, not penalised**.
- Suitable: score at least 0.75 and mandatory coverage at least 0.75
- Unsuitable: score below 0.45 or mandatory coverage below 0.34
- Partially Suitable: everything else

Then **6% of labels are moved to a neighbouring class** (Suitable or Unsuitable to Partially Suitable; Partially Suitable to either side) to simulate inconsistent human labelling. The `label_noised` column records which rows were flipped, which makes error analysis honest.

**Leakage and duplicates.** Exact duplicate pairs are removed. The train/test split and all cross-validation folds are grouped by job description id (`GroupShuffleSplit`, `GroupKFold`), and an assertion checks that no job description appears on both sides. TF-IDF is fitted inside each training fold only. The test set is used once, after model selection.

**Assumptions and limitations.**
- The labels are produced by a rule that uses the same kinds of evidence the features capture. The task is therefore partly circular: high scores show the model learned the rule, not that the rule is right.
- Resumes and job descriptions follow simple templates. Real documents are longer, messier and more varied.
- Only 8 technology roles and a limited skill vocabulary are covered.

**Potential bias.** No names, genders, ages or other demographic fields exist in the data. Education level and years of experience are still used as signals; in real populations they can correlate with demographic groups, and this was not audited.

## 7. Exploratory data analysis

`eda.py` produces 9 figures in `reports/visualizations/` and 8 findings with computed numbers in `reports/eda_findings.md`: class balance, coverage versus label, missing information, skill concentration, role differences, experience versus skills, label-noise anomaly, and repeated job descriptions as a leakage risk.

## 8. Models, tuning and experiment tracking

| Model | Settings searched (5-fold grouped CV on the training part) |
|---|---|
| Logistic Regression | `C` in 0.1, 1, 10; balanced class weights; standardised features |
| SVM (RBF) | `C` in 0.5, 1, 5, 10; `gamma` in scale, 0.1; balanced class weights; standardised features |
| Random Forest | 200 trees; `max_depth` in 4, 8, None; `min_samples_leaf` in 1, 3; balanced class weights |

Baselines: majority class, and a rule that uses only mandatory-skill coverage. Selection used macro-F1 so that the middle class cannot be ignored. Every `train.py` run appends all model results, parameters and the selected model to `reports/experiment_log.csv`.

## 9. Evaluation and reliability checks

- **Shuffled-label check:** training on randomly permuted labels gives 0.300 accuracy and 0.289 macro-F1 on the test set (chance level), so the real model's 0.917 is not a leakage artefact.
- **Overfitting:** SVM train 0.928 versus CV 0.903 (gap 0.026); test 0.914. Random Forest: train 1.000 versus CV 0.898.
- **Permutation importance (drop in macro-F1):** `mand_coverage` 0.236, `n_mand_missing` 0.156, `skill_jaccard` 0.107, `n_mand_required` 0.065, `n_resume_skills` 0.044, `edu_gap` 0.025. TF-IDF cosine similarity is not among the top six, so on these templated documents it adds little.
- **Segments (small groups, treat as hypotheses):** ML Engineer accuracy 0.833 (n=42), Data Analyst 0.867 (n=30), education not stated 0.714 (n=14). Full table: `reports/performance_by_segment.csv`.

## 10. Error analysis

20 of 240 test pairs were misclassified. **14 of them are pairs whose label was flipped on purpose**, so the model agrees with the evidence and the label is wrong; 6 are genuine model errors. Accuracy on unflipped labels is 0.973. `reports/error_analysis.md` documents 7 cases with expected result, actual result, model confidence, root cause and a possible improvement.


## 11. Limitations

1. Synthetic data with rule-based labels. Results do not transfer to real hiring.
2. Extraction is rule-based. Skills written only in free prose, resumes with headings and bullet lists instead of `Skills:` lines, and negations such as "no Docker experience" can be mishandled.
3. Field of study is not checked, only the education level.
4. The match score is an expected value of class probabilities, not a calibrated probability. A "Partially Suitable" result can have a score below 50 when probability is split.
5. Evidence-score weights and thresholds are fixed by hand.
6. Scanned PDFs (images) are not supported; there is no OCR.
7. No fairness audit and no real-data validation.
8. Per-group results use small samples.

## 12. Responsible use

Resumes contain personal data. Do not enter real personal data into the public demo. The app does not store what you type. Treat the output as decision support only, keep a human in the loop, and never use it as the sole basis for rejecting a candidate.


## 13. Deployment

The app can be hosted on Streamlit Community Cloud from this repository (entry file `app.py`, dependencies in `requirements.txt`).

## 14. Future work

- Validate on real labelled data. The public Hugging Face dataset `cnamuangtoun/resume-job-description-fit` (8,000 resume and job-description pairs with a 3-class fit label) was identified as a candidate. It has **not** been used in any result reported here; its page states no licence and no label method, so it needs review before use, and the raw data should not be redistributed.
- Replace rule-based extraction with a taxonomy-based or embedding-based skill matcher, and add a resume section parser.
- Calibrate probabilities, run a fairness audit and a leave-one-role-out test.
- Add privacy-safe logging for monitoring.