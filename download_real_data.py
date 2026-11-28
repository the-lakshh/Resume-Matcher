"""download_real_data.py
Downloads the public Hugging Face dataset cnamuangtoun/resume-job-description-fit and prints an audit.
Run once:  pip install datasets     then:  python download_real_data.py
Saved to data/raw/real_resume_jd_fit.csv (do NOT commit it: no licence is stated on the dataset page).
"""
from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUT = Path("data/raw/real_resume_jd_fit.csv")


def main():
    ds = load_dataset("cnamuangtoun/resume-job-description-fit")
    frames = []
    for split in ds:
        part = ds[split].to_pandas()
        part["hf_split"] = split
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print("Rows:", len(df), "| columns:", df.columns.tolist())
    print(df["hf_split"].value_counts())
    print("\nLabels:\n", df["label"].value_counts())
    print("\nLabel share by split:\n", pd.crosstab(df["hf_split"], df["label"], normalize="index").round(3))
    for col in ("resume_text", "job_description_text"):
        print(f"{col}: unique={df[col].nunique()} | median chars={int(df[col].str.len().median())} "
              f"| missing={int(df[col].isna().sum())}")
    tr, te = df[df["hf_split"] == "train"], df[df["hf_split"] == "test"]
    print("Resumes shared by train and test:", len(set(tr["resume_text"]) & set(te["resume_text"])))
    print("JDs shared by train and test:", len(set(tr["job_description_text"]) & set(te["job_description_text"])))
    print("Duplicate pairs:", int(df.duplicated(["resume_text", "job_description_text"]).sum()))


if __name__ == "__main__":
    main()