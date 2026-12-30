# Kidney disease classification — tabular MLflow/DVC study

A small educational tabular baseline comparing a Random Forest and support vector machine. This is a **separate project** from the kidney CT image classifier. No clinical performance or production deployment is established.

## Current implementation

- [Raw CSV snapshot](data/raw/) — dataset provenance, license and possible patient/study grouping need confirmation before redistribution or scientific use.
- [Preprocessing script](src/data_processing.py) — prepares a row-level train/test split.
- [Training script](src/train.py) — compares two classifiers and logs metrics with MLflow.
- [Draft pipeline](src/dvc.yaml) — records the intended data-versioning workflow.
- [Exploratory notebook](notebooks/experiments.ipynb) — early notebook scaffold.

**Historical code limitation:** the original preprocessing fits encodings and missing-value replacements before splitting, references the wrong CSV filename, and has no complete reproducible model-output pipeline. Any resulting scores are not independent-test or diagnostic performance. Do not use for medical decisions.

A proposed reproducibility improvement is staged on [portfolio-audit-2026-12-31](https://github.com/Ape12b/kidney_disease_classification_MLFLOW/tree/portfolio-audit-2026-12-31): training-only preprocessing, explicit model artifacts, local opt-in MLflow logging and data-free tests. It still needs an authorized dataset and group-aware holdout where possible.
