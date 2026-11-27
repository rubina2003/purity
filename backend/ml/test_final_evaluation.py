"""Unit and Integration Tests for Phase 4.3 Final Evaluation Module.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.3 - Final Model Training and Independent Test Evaluation.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn), SciPy, Seaborn, or third-party ML frameworks.
- Verifies outer test partition isolation and exact stratification counts.
- Verifies leakage-safe preprocessing reproducibility.
- Verifies structured JSON deliverables and visualization artifacts.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH
from backend.ml.final_evaluation import (
    fit_and_apply_outer_preprocessing,
    verify_outer_partition_and_data,
)

REPORTS_DIR = PROJECT_ROOT / "reports" / "model_evaluation"


class TestFinalEvaluation(unittest.TestCase):
    """Test suite for Phase 4.3 final training and independent test evaluation."""

    def test_01_outer_partition_exact_record_counts(self) -> None:
        """Verify outer partition reproduces exact 2,620 train and 656 test records."""
        X_train, X_test, y_train, y_test = verify_outer_partition_and_data()

        self.assertEqual(len(X_train), 2620)
        self.assertEqual(len(X_test), 656)
        self.assertEqual(len(X_train) + len(X_test), 3276)

        # Check exact class counts
        self.assertEqual(int(y_train.value_counts()[0]), 1598)
        self.assertEqual(int(y_train.value_counts()[1]), 1022)
        self.assertEqual(int(y_test.value_counts()[0]), 400)
        self.assertEqual(int(y_test.value_counts()[1]), 256)

        # Check feature columns and ordering
        self.assertEqual(list(X_train.columns), list(CANONICAL_FEATURES))
        self.assertEqual(list(X_test.columns), list(CANONICAL_FEATURES))

    def test_02_zero_index_overlap_no_data_leakage(self) -> None:
        """Verify that training and test partition indices have zero overlap."""
        X_train, X_test, _, _ = verify_outer_partition_and_data()
        overlap = set(X_train.index).intersection(set(X_test.index))
        self.assertEqual(len(overlap), 0, f"Detected {len(overlap)} overlapping index rows.")

    def test_03_leakage_safe_preprocessing_pipeline(self) -> None:
        """Verify preprocessing statistics are derived solely from training records."""
        X_train, X_test, _, _ = verify_outer_partition_and_data()
        X_tr_proc, X_te_proc, metadata = fit_and_apply_outer_preprocessing(X_train, X_test)

        self.assertEqual(X_tr_proc.shape, (2620, 9))
        self.assertEqual(X_te_proc.shape, (656, 9))

        # Check absence of NaNs and Infs
        self.assertFalse(X_tr_proc.isnull().any().any())
        self.assertFalse(X_te_proc.isnull().any().any())
        self.assertTrue(np.all(np.isfinite(X_tr_proc.values)))
        self.assertTrue(np.all(np.isfinite(X_te_proc.values)))

        # Verify training mean is approximately 0 and std is approximately 1
        means = X_tr_proc.mean(axis=0)
        stds = X_tr_proc.std(axis=0, ddof=0)
        np.testing.assert_allclose(means.values, np.zeros(9), atol=1e-7)
        np.testing.assert_allclose(stds.values, np.ones(9), atol=1e-7)

        # Verify metadata holds all 9 canonical features
        self.assertEqual(len(metadata["training_imputation_values"]), 9)
        self.assertEqual(len(metadata["training_scaling_means"]), 9)
        self.assertEqual(len(metadata["training_scaling_stds"]), 9)

    def test_04_results_json_structure_and_completeness(self) -> None:
        """Verify phase4_3_final_results.json exists and contains complete metrics."""
        json_path = REPORTS_DIR / "phase4_3_final_results.json"
        self.assertTrue(json_path.exists(), f"Missing results JSON at {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("metadata", data)
        self.assertIn("logistic_regression", data)
        self.assertIn("svm", data)
        self.assertIn("random_forest", data)

        required_metrics = [
            "confusion_matrix", "tn", "fp", "fn", "tp", "accuracy",
            "class_0", "class_1", "macro_avg", "balanced_accuracy", "roc_auc",
        ]

        for key in ["logistic_regression", "svm", "random_forest"]:
            m = data[key]["metrics"]
            for rm in required_metrics:
                self.assertIn(rm, m, f"Metric '{rm}' missing from {key}")

            # Verify confusion matrix consistency
            cm = m["confusion_matrix"]
            self.assertEqual(cm[0][0], m["tn"])
            self.assertEqual(cm[0][1], m["fp"])
            self.assertEqual(cm[1][0], m["fn"])
            self.assertEqual(cm[1][1], m["tp"])
            self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], 656)

    def test_05_visualizations_exist_and_non_empty(self) -> None:
        """Verify that all four required academic visualizations were created and are non-empty."""
        expected_plots = [
            "phase4_3_confusion_matrices.png",
            "phase4_3_metrics_comparison.png",
            "phase4_3_class_performance.png",
            "phase4_3_roc_curves.png",
        ]
        for plot_name in expected_plots:
            plot_path = REPORTS_DIR / plot_name
            self.assertTrue(plot_path.exists(), f"Plot {plot_name} does not exist.")
            self.assertGreater(plot_path.stat().st_size, 1000, f"Plot {plot_name} is too small / empty.")


if __name__ == "__main__":
    unittest.main()
