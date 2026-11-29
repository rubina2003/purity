"""Unit tests for manual evaluation metrics and validation workflow integrity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.1 - Baseline Model Training and Validation Evaluation.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn) is imported or used.
- Pure custom metric verification using NumPy, Pandas, and unittest.
- Controlled synthetic fixtures for deterministic metric validation.
- Verifies leakage safety of the nested split and preprocessing pipelines.
"""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data, stratified_train_test_split
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH
from backend.ml.imputation import ManualImputer
from backend.ml.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    evaluate_classification,
    f1_score,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    specificity_score,
)
from backend.ml.scaling import ManualStandardScaler


class TestManualMetrics(unittest.TestCase):
    """Unit tests for manual binary classification evaluation metrics."""

    def setUp(self) -> None:
        """Set up standard synthetic fixtures for metric tests."""
        # Standard binary ground truth and predictions:
        # y_true: [0, 0, 0, 0, 1, 1, 1, 1] (4 zeros, 4 ones)
        # y_pred: [0, 0, 1, 1, 0, 1, 1, 1]
        # Actual 0 & Pred 0: TN = 2
        # Actual 0 & Pred 1: FP = 2
        # Actual 1 & Pred 0: FN = 1
        # Actual 1 & Pred 1: TP = 3
        self.y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 1])

    # -------------------------------------------------------------------------
    # Confusion Matrix Tests
    # -------------------------------------------------------------------------

    def test_01_confusion_matrix_orientation_and_values(self) -> None:
        """Verify confusion matrix orientation: Rows=Actual [0, 1], Cols=Predicted [0, 1]."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        self.assertEqual(cm.shape, (2, 2))

        # Expected: [[TN, FP], [FN, TP]] = [[2, 2], [1, 3]]
        expected_cm = np.array([[2, 2], [1, 3]])
        np.testing.assert_array_equal(cm, expected_cm)

        # Verify individual components
        self.assertEqual(cm[0, 0], 2)  # TN
        self.assertEqual(cm[0, 1], 2)  # FP (False Potable - critical safety risk)
        self.assertEqual(cm[1, 0], 1)  # FN
        self.assertEqual(cm[1, 1], 3)  # TP

    def test_02_confusion_matrix_perfect_and_reversed(self) -> None:
        """Verify confusion matrix on perfect agreement and complete disagreement."""
        # Perfect
        cm_perf = confusion_matrix(self.y_true, self.y_true)
        np.testing.assert_array_equal(cm_perf, np.array([[4, 0], [0, 4]]))

        # Inverted
        y_inv = 1 - self.y_true
        cm_inv = confusion_matrix(self.y_true, y_inv)
        np.testing.assert_array_equal(cm_inv, np.array([[0, 4], [4, 0]]))

    # -------------------------------------------------------------------------
    # Accuracy Tests
    # -------------------------------------------------------------------------

    def test_03_accuracy_score(self) -> None:
        """Verify accuracy calculation: (TP + TN) / Total."""
        # Total = 8, Correct = TN(2) + TP(3) = 5 -> Acc = 5/8 = 0.625
        acc = accuracy_score(self.y_true, self.y_pred)
        self.assertAlmostEqual(acc, 5.0 / 8.0, places=6)

        # Perfect accuracy
        self.assertAlmostEqual(accuracy_score(self.y_true, self.y_true), 1.0, places=6)
        # Zero accuracy
        self.assertAlmostEqual(accuracy_score(self.y_true, 1 - self.y_true), 0.0, places=6)

    # -------------------------------------------------------------------------
    # Precision Tests
    # -------------------------------------------------------------------------

    def test_04_precision_class_1_and_class_0(self) -> None:
        """Verify precision calculation for both class 1 (potable) and class 0 (non-potable)."""
        # Class 1: TP / (TP + FP) = 3 / (3 + 2) = 3/5 = 0.6
        p1 = precision_score(self.y_true, self.y_pred, pos_label=1)
        self.assertAlmostEqual(p1, 0.6, places=6)

        # Class 0: TN / (TN + FN) = 2 / (2 + 1) = 2/3 = 0.666667
        p0 = precision_score(self.y_true, self.y_pred, pos_label=0)
        self.assertAlmostEqual(p0, 2.0 / 3.0, places=6)

    def test_05_macro_precision(self) -> None:
        """Verify macro precision: unweighted mean of class 0 and class 1 precision."""
        # (2/3 + 3/5) / 2 = (10/15 + 9/15) / 2 = 19/30 = 0.633333
        macro_p = macro_precision_score(self.y_true, self.y_pred)
        expected = ( (2.0 / 3.0) + 0.6 ) / 2.0
        self.assertAlmostEqual(macro_p, expected, places=6)

    # -------------------------------------------------------------------------
    # Recall Tests
    # -------------------------------------------------------------------------

    def test_06_recall_class_1_and_class_0(self) -> None:
        """Verify recall calculation for both class 1 and class 0."""
        # Class 1: TP / (TP + FN) = 3 / (3 + 1) = 3/4 = 0.75
        r1 = recall_score(self.y_true, self.y_pred, pos_label=1)
        self.assertAlmostEqual(r1, 0.75, places=6)

        # Class 0: TN / (TN + FP) = 2 / (2 + 2) = 2/4 = 0.50
        r0 = recall_score(self.y_true, self.y_pred, pos_label=0)
        self.assertAlmostEqual(r0, 0.50, places=6)

    def test_07_macro_recall(self) -> None:
        """Verify macro recall: unweighted mean of class 0 and class 1 recall."""
        # (0.50 + 0.75) / 2 = 1.25 / 2 = 0.625
        macro_r = macro_recall_score(self.y_true, self.y_pred)
        self.assertAlmostEqual(macro_r, 0.625, places=6)

    # -------------------------------------------------------------------------
    # F1-Score Tests
    # -------------------------------------------------------------------------

    def test_08_f1_score_class_1_and_class_0(self) -> None:
        """Verify F1 score calculation for both class 1 and class 0."""
        # Class 1: 2 * (0.6 * 0.75) / (0.6 + 0.75) = 2 * 0.45 / 1.35 = 0.90 / 1.35 = 2/3
        f1_1 = f1_score(self.y_true, self.y_pred, pos_label=1)
        self.assertAlmostEqual(f1_1, 2.0 / 3.0, places=6)

        # Class 0: 2 * ( (2/3) * 0.5 ) / ( (2/3) + 0.5 ) = 2 * (1/3) / (7/6) = (2/3) * (6/7) = 4/7
        f1_0 = f1_score(self.y_true, self.y_pred, pos_label=0)
        self.assertAlmostEqual(f1_0, 4.0 / 7.0, places=6)

    def test_09_macro_f1(self) -> None:
        """Verify macro F1: unweighted mean of class 0 and class 1 F1 scores."""
        # ((4/7) + (2/3)) / 2 = (12/21 + 14/21) / 2 = 26/42 = 13/21 = 0.619048
        macro_f = macro_f1_score(self.y_true, self.y_pred)
        expected = ((4.0 / 7.0) + (2.0 / 3.0)) / 2.0
        self.assertAlmostEqual(macro_f, expected, places=6)

    # -------------------------------------------------------------------------
    # Balanced Accuracy Tests
    # -------------------------------------------------------------------------

    def test_10_balanced_accuracy_score(self) -> None:
        """Verify balanced accuracy: (Recall_0 + Recall_1) / 2."""
        # Recall_0 = 0.5, Recall_1 = 0.75 -> Balanced Acc = 0.625
        bal_acc = balanced_accuracy_score(self.y_true, self.y_pred)
        self.assertAlmostEqual(bal_acc, 0.625, places=6)

    # -------------------------------------------------------------------------
    # Zero-Division Handling Tests
    # -------------------------------------------------------------------------

    def test_11_zero_division_handling(self) -> None:
        """Verify zero-division handling returns consistent float (0.0) without error."""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])

        # For class 1: TP=0, FP=0 -> Denom=0
        p1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0.0)
        r1 = recall_score(y_true, y_pred, pos_label=1, zero_division=0.0)
        f1_1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0.0)

        self.assertEqual(p1, 0.0)
        self.assertEqual(r1, 0.0)
        self.assertEqual(f1_1, 0.0)

        # Custom zero_division parameter value
        p1_custom = precision_score(y_true, y_pred, pos_label=1, zero_division=1.0)
        self.assertEqual(p1_custom, 1.0)

    # -------------------------------------------------------------------------
    # ROC-AUC Tests
    # -------------------------------------------------------------------------

    def test_12_roc_auc_perfect_ranking(self) -> None:
        """Verify ROC-AUC returns 1.0 for perfectly separated scores."""
        y_true = np.array([0, 0, 1, 1])
        scores_perf = np.array([0.1, 0.2, 0.8, 0.9])
        auc = roc_auc_score(y_true, scores_perf)
        self.assertAlmostEqual(auc, 1.0, places=6)

    def test_13_roc_auc_reversed_ranking(self) -> None:
        """Verify ROC-AUC returns 0.0 for completely inverted scores."""
        y_true = np.array([0, 0, 1, 1])
        scores_inv = np.array([0.9, 0.8, 0.2, 0.1])
        auc = roc_auc_score(y_true, scores_inv)
        self.assertAlmostEqual(auc, 0.0, places=6)

    def test_14_roc_auc_all_tied_scores(self) -> None:
        """Verify ROC-AUC returns 0.5 when all scores are tied."""
        y_true = np.array([0, 0, 1, 1])
        scores_tied = np.array([0.5, 0.5, 0.5, 0.5])
        auc = roc_auc_score(y_true, scores_tied)
        self.assertAlmostEqual(auc, 0.5, places=6)

    def test_15_roc_auc_partial_ties(self) -> None:
        """Verify ROC-AUC handles partially tied scores accurately with Wilcoxon-Mann-Whitney."""
        # Positives: [0.6, 0.8], Negatives: [0.2, 0.6]
        # Pos 0.8 > Neg 0.2 (1.0), Pos 0.8 > Neg 0.6 (1.0)
        # Pos 0.6 > Neg 0.2 (1.0), Pos 0.6 == Neg 0.6 (0.5 tie)
        # Total positive points: 1.0 + 1.0 + 1.0 + 0.5 = 3.5 out of 4 pairs
        # Expected AUC: 3.5 / 4 = 0.875
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.2, 0.6, 0.6, 0.8])
        auc = roc_auc_score(y_true, y_score)
        self.assertAlmostEqual(auc, 0.875, places=6)

    def test_16_roc_auc_negative_svm_decision_scores(self) -> None:
        """Verify ROC-AUC works identically with uncalibrated negative and positive SVM margins."""
        # Raw decision scores can be negative, zero, or positive real numbers
        y_true = np.array([0, 0, 1, 1])
        scores_svm = np.array([-2.5, -0.8, 0.4, 3.1])
        auc = roc_auc_score(y_true, scores_svm)
        self.assertAlmostEqual(auc, 1.0, places=6)

    def test_17_roc_curve_coordinates(self) -> None:
        """Verify roc_curve returns valid (fpr, tpr, thresholds) monotonically bounded in [0, 1]."""
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.4, 0.35, 0.8])
        fpr, tpr, thresholds = roc_curve(y_true, y_score)

        self.assertEqual(fpr[0], 0.0)
        self.assertEqual(tpr[0], 0.0)
        self.assertEqual(fpr[-1], 1.0)
        self.assertEqual(tpr[-1], 1.0)
        self.assertTrue(np.all(np.diff(fpr) >= 0.0))
        self.assertTrue(np.all(np.diff(tpr) >= 0.0))

    # -------------------------------------------------------------------------
    # Input Validation and Rejection Tests
    # -------------------------------------------------------------------------

    def test_18_reject_empty_inputs(self) -> None:
        """Verify empty target and prediction arrays are rejected with ValueError."""
        with self.assertRaises(ValueError):
            accuracy_score([], [])
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            roc_auc_score([], [])

    def test_19_reject_mismatched_lengths(self) -> None:
        """Verify mismatched sample lengths between actual and predicted are rejected."""
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1, 0], [0, 1])
        with self.assertRaises(ValueError):
            accuracy_score([0, 1, 0], [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            roc_auc_score([0, 1, 0], [0.5, 0.6])

    def test_20_reject_non_binary_labels(self) -> None:
        """Verify non-binary target labels (multiclass, negative, continuous) are rejected."""
        # Multiclass [0, 1, 2]
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1, 2], [0, 1, 0])
        # Continuous target labels [0.2, 0.8]
        with self.assertRaises(ValueError):
            precision_score([0.2, 0.8], [0, 1])
        # Negative labels [-1, 1]
        with self.assertRaises(ValueError):
            recall_score([-1, 1], [0, 1])

    def test_21_reject_nan_and_infinite_values(self) -> None:
        """Verify NaN and Inf values in targets or scores are strictly rejected."""
        with self.assertRaises(ValueError):
            confusion_matrix([0, np.nan], [0, 1])
        with self.assertRaises(ValueError):
            accuracy_score([0, 1], [0, np.inf])
        with self.assertRaises(ValueError):
            roc_auc_score([0, 1], [0.5, np.nan])
        with self.assertRaises(ValueError):
            roc_auc_score([0, 1], [np.inf, 0.5])

    def test_22_reject_single_class_in_roc_auc(self) -> None:
        """Verify ROC-AUC raises ValueError when y_true contains only one distinct class."""
        with self.assertRaises(ValueError):
            roc_auc_score([1, 1, 1], [0.2, 0.5, 0.8])
        with self.assertRaises(ValueError):
            roc_auc_score([0, 0, 0], [0.2, 0.5, 0.8])

    def test_23_reject_multidimensional_inputs(self) -> None:
        """Verify 2D arrays with > 1 column or 3D arrays are rejected."""
        with self.assertRaises(ValueError):
            confusion_matrix(np.zeros((4, 2)), np.zeros(4))
        with self.assertRaises(ValueError):
            roc_auc_score(np.zeros((4, 2)), np.zeros(4))

    def test_24_reject_invalid_pos_label(self) -> None:
        """Verify pos_label other than 0 or 1 is rejected."""
        with self.assertRaises(ValueError):
            precision_score(self.y_true, self.y_pred, pos_label=2)
        with self.assertRaises(ValueError):
            recall_score(self.y_true, self.y_pred, pos_label=-1)

    # -------------------------------------------------------------------------
    # Comprehensive evaluate_classification Report Function Test
    # -------------------------------------------------------------------------

    def test_25_evaluate_classification_dict_structure(self) -> None:
        """Verify evaluate_classification returns structured dictionary with all metrics."""
        scores = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.9, 0.85])
        metrics = evaluate_classification(self.y_true, self.y_pred, y_score=scores)

        self.assertIn("confusion_matrix", metrics)
        self.assertIn("accuracy", metrics)
        self.assertIn("class_0", metrics)
        self.assertIn("class_1", metrics)
        self.assertIn("macro_avg", metrics)
        self.assertIn("balanced_accuracy", metrics)
        self.assertIn("roc_auc", metrics)

        # Check sub-keys
        self.assertIn("precision", metrics["class_0"])
        self.assertIn("recall", metrics["class_0"])
        self.assertIn("f1", metrics["class_0"])
        self.assertIn("support", metrics["class_0"])
        self.assertEqual(metrics["class_0"]["support"], 4)
        self.assertEqual(metrics["class_1"]["support"], 4)
        self.assertIsNotNone(metrics["roc_auc"])
        self.assertIn("specificity", metrics)
        self.assertIn("mcc", metrics)
        self.assertIn("average_precision", metrics)
        self.assertIsNotNone(metrics["average_precision"])

    # -------------------------------------------------------------------------
    # Stage 1 Corrections & Extended Metrics Tests
    # -------------------------------------------------------------------------

    def test_28_stage1_reject_strings_booleans_none_and_bool_pos_label(self) -> None:
        """Stage 1: Reject string labels, boolean labels, object arrays with None, and bool pos_label."""
        with self.assertRaises(TypeError):
            confusion_matrix(["0", "1", "0", "1"], ["0", "1", "1", "0"])
        with self.assertRaises(TypeError):
            confusion_matrix([False, True, False, True], [False, True, True, False])
        with self.assertRaises(TypeError):
            roc_auc_score([0, 1, 0, 1], [False, True, False, True])
        with self.assertRaises(TypeError):
            roc_auc_score([0, 1, 0, 1], ["0.1", "0.9", "0.2", "0.8"])
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([0, 1, None, 0], dtype=object), [0, 1, 0, 0])
        with self.assertRaises(TypeError):
            precision_score(self.y_true, self.y_pred, pos_label=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            recall_score(self.y_true, self.y_pred, pos_label=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            f1_score(self.y_true, self.y_pred, pos_label=True)  # type: ignore[arg-type]

    def test_29_stage1_single_class_balanced_accuracy_and_macro_conventions(self) -> None:
        """Stage 1: Verify single-class conventions for balanced_accuracy and macro metrics."""
        y_single = np.array([0, 0, 0, 0])

        # 1. All-correct predictions on single-class ground truth -> 1.0 across all
        y_pred_perfect = np.array([0, 0, 0, 0])
        self.assertAlmostEqual(balanced_accuracy_score(y_single, y_pred_perfect), 1.0, places=6)
        self.assertAlmostEqual(macro_precision_score(y_single, y_pred_perfect), 1.0, places=6)
        self.assertAlmostEqual(macro_recall_score(y_single, y_pred_perfect), 1.0, places=6)
        self.assertAlmostEqual(macro_f1_score(y_single, y_pred_perfect), 1.0, places=6)

        # 2. Partially incorrect (1 false positive of absent class 1)
        y_pred_partial = np.array([0, 0, 0, 1])
        # balanced_accuracy averages strictly over present ground-truth classes ({0}) -> 3/4 = 0.75
        self.assertAlmostEqual(balanced_accuracy_score(y_single, y_pred_partial), 0.75, places=6)
        # macro averages over union(y_true, y_pred) = {0, 1}: p0=1.0, p1=0.0 -> 0.5; r0=0.75, r1=0.0 -> 0.375
        self.assertAlmostEqual(macro_precision_score(y_single, y_pred_partial), 0.5, places=6)
        self.assertAlmostEqual(macro_recall_score(y_single, y_pred_partial), 0.375, places=6)
        self.assertAlmostEqual(macro_f1_score(y_single, y_pred_partial), (6.0 / 7.0) / 2.0, places=6)

        # 3. All-incorrect predictions -> 0.0 across all
        y_pred_wrong = np.array([1, 1, 1, 1])
        self.assertAlmostEqual(balanced_accuracy_score(y_single, y_pred_wrong), 0.0, places=6)
        self.assertAlmostEqual(macro_precision_score(y_single, y_pred_wrong), 0.0, places=6)
        self.assertAlmostEqual(macro_recall_score(y_single, y_pred_wrong), 0.0, places=6)
        self.assertAlmostEqual(macro_f1_score(y_single, y_pred_wrong), 0.0, places=6)

    def test_30_stage1_roc_curve_inf_threshold_and_auc_equivalence(self) -> None:
        """Stage 1: Verify roc_curve initial +inf threshold and exact equivalence with roc_auc_score."""
        # Very large finite scores where max_score + 1.0 == max_score in float64
        y_true = np.array([0, 0, 1, 1])
        y_huge = np.array([1e18, 2e18, 3e18, 4e18])
        fpr, tpr, thresholds = roc_curve(y_true, y_huge)
        self.assertTrue(np.isposinf(thresholds[0]))
        self.assertGreater(thresholds[0], thresholds[1])

        # Exact equivalence against Wilcoxon-Mann-Whitney ROC-AUC with ties and negative SVM margins
        y_tied = np.array([0, 0, 0, 1, 1, 1])
        s_tied = np.array([-3.5, -0.2, 0.5, -0.2, 0.5, 2.7])
        fpr_t, tpr_t, _ = roc_curve(y_tied, s_tied)
        trapz_auc = float(np.trapezoid(tpr_t, fpr_t)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_t, fpr_t))
        self.assertAlmostEqual(trapz_auc, roc_auc_score(y_tied, s_tied), places=12)

    def test_31_stage1_specificity_and_matthews_corrcoef(self) -> None:
        """Stage 1: Verify specificity_score and matthews_corrcoef on exact known examples."""
        # SetUp fixture: TN=2, FP=2, FN=1, TP=3
        # Specificity = TN / (TN + FP) = 2 / 4 = 0.5
        self.assertAlmostEqual(specificity_score(self.y_true, self.y_pred), 0.5, places=6)
        # MCC = (3*2 - 2*1) / sqrt((3+2)*(3+1)*(2+2)*(2+1)) = 4 / sqrt(5*4*4*3) = 4 / sqrt(240)
        expected_mcc = 4.0 / np.sqrt(240.0)
        self.assertAlmostEqual(matthews_corrcoef(self.y_true, self.y_pred), expected_mcc, places=6)

        # Perfect (+1.0), inverted (-1.0), and degenerate majority-only prediction (0.0)
        self.assertAlmostEqual(matthews_corrcoef(self.y_true, self.y_true), 1.0, places=6)
        self.assertAlmostEqual(matthews_corrcoef(self.y_true, 1 - self.y_true), -1.0, places=6)
        self.assertAlmostEqual(matthews_corrcoef(self.y_true, np.zeros_like(self.y_true)), 0.0, places=6)

        # Zero-division specificity (no class 0 samples)
        self.assertEqual(specificity_score([1, 1, 1], [1, 0, 1], zero_division=0.0), 0.0)

    def test_32_stage1_precision_recall_curve_and_stepwise_average_precision(self) -> None:
        """Stage 1: Verify precision_recall_curve and stepwise average_precision_score (incl. ties & SVM margins)."""
        # Hand-calculated example: y_true=[0, 0, 1, 1], y_score=[0.1, 0.4, 0.35, 0.8]
        # Ordered desc: (0.8, 1)->P=1.0,R=0.5; (0.4, 0)->P=0.5,R=0.5; (0.35, 1)->P=2/3,R=1.0; (0.1, 0)->P=0.5,R=1.0
        # Stepwise AP = (0.5-0.0)*1.0 + (0.5-0.5)*0.5 + (1.0-0.5)*(2/3) + (1.0-1.0)*0.5 = 0.5 + 1/3 = 5/6
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.4, 0.35, 0.8])
        prec, rec, thresh = precision_recall_curve(y_true, y_score)

        self.assertEqual(len(prec), len(thresh) + 1)
        self.assertEqual(len(rec), len(thresh) + 1)
        self.assertEqual(rec[0], 1.0)
        self.assertEqual(rec[-1], 0.0)
        self.assertEqual(prec[-1], 1.0)
        self.assertTrue(np.all(np.diff(thresh) > 0.0))
        self.assertAlmostEqual(average_precision_score(y_true, y_score), 5.0 / 6.0, places=10)

        # Tied scores: y_score=[0.2, 0.6, 0.6, 0.8] -> boundaries 0.8 (P=1,R=0.5), 0.6 (P=2/3,R=1.0), 0.2 (P=0.5,R=1.0)
        # Stepwise AP = 0.5*1.0 + 0.5*(2/3) = 5/6
        y_tied_scores = np.array([0.2, 0.6, 0.6, 0.8])
        self.assertAlmostEqual(average_precision_score(y_true, y_tied_scores), 5.0 / 6.0, places=10)

        # All-tied scores -> AP equals positive class prevalence (2/4 = 0.5)
        self.assertAlmostEqual(average_precision_score(y_true, [0.5, 0.5, 0.5, 0.5]), 0.5, places=10)

        # Negative / unbounded SVM decision scores (perfect separation -> AP = 1.0)
        self.assertAlmostEqual(average_precision_score(y_true, [-5.2, -0.3, 0.1, 4.8]), 1.0, places=10)

        # Single-class y_true must raise ValueError
        with self.assertRaises(ValueError):
            average_precision_score([0, 0, 0], [0.1, 0.4, 0.8])


class TestValidationExperimentLeakageAndIntegrity(unittest.TestCase):
    """Test suite verifying validation workflow partitioning, leakage safety, and preprocessing."""

    def test_26_nested_data_partitioning_exact_sizes(self) -> None:
        """Verify nested split reproduces exact record counts and stratified class counts."""
        # 1. Outer split (Phase 2): 2620 train pool, 656 reserved test
        X_outer_train, X_outer_test, y_outer_train, y_outer_test = load_and_split_data(
            DEFAULT_DATA_PATH, test_size=0.20, random_state=42
        )
        self.assertEqual(len(X_outer_train), 2620)
        self.assertEqual(len(X_outer_test), 656)
        self.assertEqual(int((y_outer_train == 0).sum()), 1598)
        self.assertEqual(int((y_outer_train == 1).sum()), 1022)
        self.assertEqual(int((y_outer_test == 0).sum()), 400)
        self.assertEqual(int((y_outer_test == 1).sum()), 256)

        # 2. Inner split (Phase 4.1): 2096 inner train, 524 validation
        X_inner_train, X_val, y_inner_train, y_val = stratified_train_test_split(
            X_outer_train, y_outer_train, test_size=0.20, random_state=2026
        )
        self.assertEqual(len(X_inner_train), 2096)
        self.assertEqual(len(X_val), 524)
        self.assertEqual(int((y_inner_train == 0).sum()), 1278)
        self.assertEqual(int((y_inner_train == 1).sum()), 818)
        self.assertEqual(int((y_val == 0).sum()), 320)
        self.assertEqual(int((y_val == 1).sum()), 204)

        # 3. Disjoint partitions
        self.assertTrue(set(X_inner_train.index).isdisjoint(set(X_val.index)))
        self.assertTrue(set(X_outer_train.index).isdisjoint(set(X_outer_test.index)))

    def test_27_leakage_safe_preprocessing_pipelines(self) -> None:
        """Verify imputation and scaling are fitted strictly on X_inner_train without leakage."""
        X_outer_train, _, y_outer_train, _ = load_and_split_data(
            DEFAULT_DATA_PATH, test_size=0.20, random_state=42
        )
        X_inner_train, X_val, _, _ = stratified_train_test_split(
            X_outer_train, y_outer_train, test_size=0.20, random_state=2026
        )

        for strategy in ("mean", "median"):
            # 1. Fit imputer ONLY on X_inner_train
            imputer = ManualImputer(strategy=strategy)
            imputer.fit(X_inner_train)

            # Imputed subsets
            X_it_imp = imputer.transform(X_inner_train)
            X_val_imp = imputer.transform(X_val)

            # 2. Fit scaler ONLY on imputed X_inner_train
            scaler = ManualStandardScaler()
            scaler.fit(X_it_imp)

            X_it_scaled = scaler.transform(X_it_imp)
            X_val_scaled = scaler.transform(X_val_imp)

            # Verification of shapes and canonical ordering
            self.assertEqual(X_it_scaled.shape, (2096, 9))
            self.assertEqual(X_val_scaled.shape, (524, 9))
            self.assertEqual(list(X_it_scaled.columns), CANONICAL_FEATURES)
            self.assertEqual(list(X_val_scaled.columns), CANONICAL_FEATURES)

            # Verification of no NaNs or infs
            self.assertFalse(X_it_scaled.isna().any().any())
            self.assertFalse(X_val_scaled.isna().any().any())
            self.assertTrue(np.all(np.isfinite(X_it_scaled.to_numpy())))
            self.assertTrue(np.all(np.isfinite(X_val_scaled.to_numpy())))

            # Scaled training mean should be approximately 0.0 and std approximately 1.0
            np.testing.assert_allclose(X_it_scaled.mean(axis=0).to_numpy(), np.zeros(9), atol=1e-6)
            np.testing.assert_allclose(X_it_scaled.std(axis=0, ddof=0).to_numpy(), np.ones(9), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
