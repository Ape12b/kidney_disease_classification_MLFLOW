"""Fit preprocessing and baseline estimators on training rows only."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from data_processing import ROOT, NUMERIC, CATEGORICAL


def make_pipeline(estimator):
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL),
        ])),
        ("model", estimator),
    ])


def train_models(data_dir=None, output_dir=None, track=False):
    data_dir = Path(data_dir) if data_dir else ROOT / "data/processed"
    output_dir = Path(output_dir) if output_dir else ROOT / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze("columns")
    estimators = {
        "random_forest": RandomForestClassifier(random_state=42),
        "svm": SVC(random_state=42),
    }
    if track:
        import mlflow
        import mlflow.sklearn
        # Use the project's local tracking directory only on explicit request.
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("kidney-tabular-demo")
    report = {}
    for name, estimator in estimators.items():
        model = make_pipeline(estimator)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        result = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=["ckd", "notckd"]).tolist(),
        }
        report[name] = result
        joblib.dump(model, output_dir / f"{name}_model.pkl")
        if track:
            with mlflow.start_run(run_name=name):
                mlflow.log_metrics({k: v for k, v in result.items() if k != "confusion_matrix"})
                mlflow.sklearn.log_model(model, name)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", action="store_true", help="Log to local MLflow tracking")
    args = parser.parse_args()
    print(json.dumps(train_models(track=args.track), indent=2))
