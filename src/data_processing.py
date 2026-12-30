"""Prepare raw row-level splits without fitting any data-dependent preprocessing.

Run from any directory; the default CSV is the file checked into this repository.
This is a machine-learning workflow example, not a clinical classifier.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
CATEGORICAL = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
TARGET = "classification"


def clean_string(value):
    if pd.isna(value):
        return np.nan
    cleaned = str(value).strip().lower()
    return np.nan if cleaned in {"", "?", "nan"} else cleaned


def preprocess_data(filepath=None, out_dir=None):
    filepath = Path(filepath) if filepath else ROOT / "data/raw/kidney_disease.csv"
    out_dir = Path(out_dir) if out_dir else ROOT / "data/processed"
    df = pd.read_csv(filepath)
    required = set(NUMERIC + CATEGORICAL + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    # 'id' is deliberately excluded; it is not assumed to be a patient identifier.
    X = df[NUMERIC + CATEGORICAL].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col].map(clean_string), errors="coerce")
    for col in CATEGORICAL:
        X[col] = X[col].map(clean_string)
    y = df[TARGET].map(clean_string)
    if set(y.unique()) != {"ckd", "notckd"}:
        raise ValueError("Expected exactly the ckd/notckd labels; check the dataset")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("X_train", X_train), ("X_test", X_test),
                         ("y_train", y_train), ("y_test", y_test)):
        values.to_csv(out_dir / f"{name}.csv", index=False)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    preprocess_data()
