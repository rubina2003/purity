"""Unit tests for Phase 4.2 hyperparameter tuning module and data integrity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.2 - Hyperparameter Tuning and Model Selection.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn) is imported or used.
- Verifies tuning functions, parameter validity, reproducibility, and leakage protection.
- Ensures outer test set (656 records) is never accessed or mutated.
"""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.metrics import evaluate_classification
from backend.ml.random_forest import ManualRandomForest
from backend.ml.svm import ManualSVM
from backend.ml.tune_models import (
    evaluate_majority_baseline,
    get_preprocessed_data,
    run_logistic_regression_threshold_study,
)


class TestHyperparameterTuning(unittest.TestCase):
    """Test suite for Phase 4.2 tuning functions and experimental safety."""

    def test_01_preprocessed_data_partition_integrity(self) -> None:
        """Verify get_preprocessed_data yields exact sample counts and canonical feature order."""
        X_it_mean, X_va_mean, X_it_med, X_va_med, y_it, y_va = get_preprocessed_data()

        # Check shapes
        self.assertEqual(X_it_mean.shape, (2096, 9))
        self.assertEqual(X_va_mean.shape, (524, 9))
        self.assertEqual(X_it_med.shape, (2096, 9))
        self.assertEqual(X_va_med.shape, (524, 9))
        self.assertEqual(len(y_it), 2096)
        self.assertEqual(len(y_va), 524)

        # Check canonical columns
        self.assertEqual(list(X_it_mean.columns), CANONICAL_FEATURES)
        self.assertEqual(list(X_va_mean.columns), CANONICAL_FEATURES)
        self.assertEqual(list(X_it_med.columns), CANONICAL_FEATURES)
        self.assertEqual(list(X_va_med.columns), CANONICAL_FEATURES)

        # Check no missing or infinite values
        self.assertFalse(X_it_mean.isna().any().any())
        self.assertFalse(X_va_mean.isna().any().any())
        self.assertFalse(X_it_med.isna().any().any())
        self.assertFalse(X_va_med.isna().any().any())
        self.assertTrue(np.all(np.isfinite(X_it_mean.to_numpy())))
        self.assertTrue(np.all(np.isfinite(X_va_mean.to_numpy())))

        # Check disjoint index sets between inner train and validation
        self.assertTrue(set(X_it_mean.index).isdisjoint(set(X_va_mean.index)))

    def test_02_outer_test_set_isolation(self) -> None:
        """Verify outer test partition of 656 records is completely isolated from tuning data."""
        X_outer_train, X_outer_test, _, _ = load_and_split_data(
            DEFAULT_DATA_PATH, test_size=0.20, random_state=42
        )
        self.assertEqual(len(X_outer_test), 656)

        X_it_mean, X_va_mean, _, _, _, _ = get_preprocessed_data()

        # Both inner training and validation must be strictly subsets of outer training
        self.assertTrue(set(X_it_mean.index).issubset(set(X_outer_train.index)))
        self.assertTrue(set(X_va_mean.index).issubset(set(X_outer_train.index)))

        # Neither inner training nor validation can overlap with outer test
        self.assertTrue(set(X_it_mean.index).isdisjoint(set(X_outer_test.index)))
        self.assertTrue(set(X_va_mean.index).isdisjoint(set(X_outer_test.index)))

    def test_03_majority_baseline_reference(self) -> None:
        """Verify majority class reference baseline correctly predicts class 0 for all samples."""
        y_synthetic = pd.Series([0, 0, 0, 1, 1])
        ref = evaluate_majority_baseline(y_synthetic)

        self.assertEqual(ref["candidate_id"], "REF-Majority")
        self.assertEqual(ref["metrics"]["confusion_matrix"], [[3, 0], [2, 0]])
        self.assertEqual(ref["metrics"]["accuracy"], 3.0 / 5.0)
        self.assertEqual(ref["metrics"]["class_0"]["recall"], 1.0)
        self.assertEqual(ref["metrics"]["class_1"]["recall"], 0.0)

    def test_04_threshold_study_monotonicity(self) -> None:
        """Verify threshold analysis produces monotonically non-increasing potable recall."""
        # Create a synthetic dataset with known probabilities
        rng = np.random.default_rng(42)
        X_tr = pd.DataFrame(rng.normal(size=(20, 9)), columns=CANONICAL_FEATURES)
        y_tr = pd.Series(rng.integers(0, 2, size=20))
        X_va = pd.DataFrame(rng.normal(size=(10, 9)), columns=CANONICAL_FEATURES)
        y_va = pd.Series(rng.integers(0, 2, size=10))

        best_cand = {"params": {"lr": 0.01, "epochs": 50}}
        results = run_logistic_regression_threshold_study(X_tr, y_tr, X_va, y_va, best_cand)

        thresholds = [r["threshold"] for r in results]
        recalls_class_1 = [r["metrics"]["class_1"]["recall"] for r in results]

        # Higher threshold => fewer positive predictions => non-increasing potable recall
        for i in range(len(recalls_class_1) - 1):
            self.assertGreaterEqual(recalls_class_1[i], recalls_class_1[i + 1])


if __name__ == "__main__":
    unittest.main()
