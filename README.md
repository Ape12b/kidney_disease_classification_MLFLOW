# Kidney disease classification — tabular MLflow/DVC study

Educational baseline comparing a Random Forest and a support vector machine on a tabular dataset. Separate from the CT image classifier. No clinical performance is established.

## Reproducible workflow

1. Confirm the existing CSV's source, license, patient/study grouping, and permitted uses before running the real dataset.
2. Prepare the environment: `python -m venv .venv`, activate it for your shell, then `python -m pip install -r requirements.txt`.
3. First run only the synthetic checks: `python -m unittest discover -s tests -v`.
4. In an authorized checkout run `python src/data_processing.py`, then `python src/train.py`. The second command fits preprocessing and both models only on the stratified training rows, evaluates on the held-out rows, and writes two complete sklearn pipelines and `models/metrics.json`.
5. Optional: `python src/train.py --track` logs experiments to the repository-local MLflow store. No tracking server is required; external tracking is not enabled by these commands.

The DVC stages in `src/dvc.yaml` use the repository root as their working directory and explicitly declare processed data and output models. Initialize DVC if using that workflow; a full DVC run and real-data MLflow logging have not been exercised in this audit.

## What changed and what remains unverified

- Numeric median imputation, scaling and categorical imputation/encoding now fit on training data only; unknown test categories are tolerated by the encoder.
- The identifier column is excluded from features; label whitespace and numeric missing-value markers are normalized without estimating parameters from the full CSV.
- The default input filename matches the checked-in `data/raw/kidney_disease.csv`.
- The train/test split is stratified at **row level only**. If multiple records belong to the same patient, use a verified patient/group split before scientific interpretation. Data-use rights and appropriate clinical endpoints remain unresolved.
- The test suite uses synthetic rows; it checks disjoint row indices, fit-time imputation, unseen categories, saved pipelines and aggregate metric output. It does not verify accuracy on a disease population.

This repository is an educational demonstration, not a medical device or decision tool.
