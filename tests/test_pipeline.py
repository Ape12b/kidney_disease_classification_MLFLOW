"""Synthetic, data-free regression tests for the tabular pipeline."""
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_processing import NUMERIC, CATEGORICAL, preprocess_data
from train import make_pipeline, train_models


def fake_data():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(30):
        row = {col: float(rng.normal() + i) for col in NUMERIC}
        row.update({col: "yes" if i % 2 == 0 else "no" for col in CATEGORICAL})
        row.update({"id": i, "classification": " ckd\t" if i % 2 == 0 else "notckd"})
        rows.append(row)
    rows[0]["pcv"] = "?"
    rows[1]["htn"] = "?"
    return pd.DataFrame(rows)


class TestPipeline(unittest.TestCase):
    def test_full_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "data.csv"
            fake_data().to_csv(raw, index=False)
            X_train, X_test, y_train, y_test = preprocess_data(raw, root / "processed")
            self.assertEqual(len(X_train) + len(X_test), 30)
            self.assertEqual(set(X_train.index).intersection(X_test.index), set())
            self.assertNotIn("id", X_train.columns)
            self.assertEqual(set(y_train), {"ckd", "notckd"})
            results = train_models(root / "processed", root / "models")
            self.assertEqual(set(results), {"random_forest", "svm"})
            self.assertTrue((root / "models" / "metrics.json").is_file())
            clf = joblib.load(root / "models" / "svm_model.pkl")
            self.assertEqual(len(clf.predict(X_test)), len(y_test))

    def test_fit_training_only_and_handle_unseen_category(self):
        data = fake_data().replace("?", np.nan)
        for c in NUMERIC:
            data[c] = pd.to_numeric(data[c])
        X = data[NUMERIC + CATEGORICAL]
        clf = make_pipeline(RandomForestClassifier(random_state=42))
        clf.fit(X.iloc[:20], data.classification.iloc[:20])
        numeric = clf.named_steps["preprocess"].named_transformers_["numeric"]
        np.testing.assert_allclose(numeric.named_steps["impute"].statistics_,
                                   X.iloc[:20][NUMERIC].median().to_numpy())
        test = X.iloc[20:].copy()
        test.loc[:, "htn"] = "unseen"
        self.assertEqual(len(clf.predict(test)), 10)


if __name__ == "__main__":
    unittest.main()
