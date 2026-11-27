"""Manual Binary Classification Evaluation Metrics for Purity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.1 - Baseline Model Training and Validation Evaluation.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Absolutely NO Scikit-learn (sklearn), SciPy, or machine learning libraries.
- Pure custom metric calculations implemented using Python arithmetic and NumPy.
- Fully vectorized NumPy operations for ranking, confusion matrix, and curve computation.
- Canonical confusion matrix orientation:
    Rows: Actual classes [0, 1]
    Cols: Predicted classes [0, 1]
    C = [[TN, FP],
         [FN, TP]]
- Class 0: Non-potable (water not safe for drinking).
- Class 1: Potable (water safe for drinking).
- Safe zero-division handling for precision, recall, and F1.
- Strict input validation: length matching, binary labels {0, 1}, finite continuous scores.
- ROC-AUC uses continuous scores (probabilities or SVM decision scores) with tie handling.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Input Validation Helpers
# -----------------------------------------------------------------------------

def _validate_binary_targets(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and sanitize binary actual and predicted target sequences.

    Args:
        y_true: Ground truth binary target labels.
        y_pred: Predicted binary class labels.

    Returns:
        Tuple of validated 1D NumPy arrays (y_true_arr, y_pred_arr) of dtype int.

    Raises:
        TypeError: If inputs are of unsupported types.
        ValueError: If inputs are empty, have mismatched lengths, contain non-finite
            values, or contain values other than binary labels {0, 1}.
    """
    # Convert pd.Series or lists to NumPy arrays
    if isinstance(y_true, pd.Series):
        y_true_arr = y_true.to_numpy()
    elif isinstance(y_true, (list, tuple, np.ndarray)):
        y_true_arr = np.asarray(y_true)
    else:
        raise TypeError(f"y_true must be an array-like, got {type(y_true).__name__}.")

    if isinstance(y_pred, pd.Series):
        y_pred_arr = y_pred.to_numpy()
    elif isinstance(y_pred, (list, tuple, np.ndarray)):
        y_pred_arr = np.asarray(y_pred)
    else:
        raise TypeError(f"y_pred must be an array-like, got {type(y_pred).__name__}.")

    # Empty validation
    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("y_true and y_pred cannot be empty.")

    # Flatten if shape is (N, 1) or check 1D
    if y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1:
        y_true_arr = y_true_arr.ravel()
    elif y_true_arr.ndim != 1:
        raise ValueError(f"y_true must be 1-dimensional, got shape {y_true_arr.shape}.")

    if y_pred_arr.ndim == 2 and y_pred_arr.shape[1] == 1:
        y_pred_arr = y_pred_arr.ravel()
    elif y_pred_arr.ndim != 1:
        raise ValueError(f"y_pred must be 1-dimensional, got shape {y_pred_arr.shape}.")

    # Length match validation
    if y_true_arr.size != y_pred_arr.size:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_arr.size} samples, but y_pred has {y_pred_arr.size} samples."
        )

    # Missing and non-finite validation
    if np.issubdtype(y_true_arr.dtype, np.floating) and not np.all(np.isfinite(y_true_arr)):
        raise ValueError("y_true contains non-finite (NaN or Inf) values.")
    if np.issubdtype(y_pred_arr.dtype, np.floating) and not np.all(np.isfinite(y_pred_arr)):
        raise ValueError("y_pred contains non-finite (NaN or Inf) values.")

    # Check for non-numeric/string values
    try:
        y_true_float = y_true_arr.astype(float)
        y_pred_float = y_pred_arr.astype(float)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Target labels must be numeric binary values {0, 1}: {err}") from err

    # Check binary values {0, 1}
    unique_true = np.unique(y_true_float)
    unique_pred = np.unique(y_pred_float)

    if not set(unique_true).issubset({0.0, 1.0}):
        raise ValueError(
            f"y_true contains non-binary labels: {unique_true.tolist()}. Expected labels in {{0, 1}}."
        )
    if not set(unique_pred).issubset({0.0, 1.0}):
        raise ValueError(
            f"y_pred contains non-binary labels: {unique_pred.tolist()}. Expected labels in {{0, 1}}."
        )

    return y_true_arr.astype(int), y_pred_arr.astype(int)


def _validate_score_inputs(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate ground truth binary labels and continuous model scores.

    Args:
        y_true: Ground truth binary target labels.
        y_score: Continuous decision scores or probability estimates.

    Returns:
        Tuple of validated 1D NumPy arrays (y_true_arr, y_score_arr).

    Raises:
        TypeError: If inputs are of unsupported types.
        ValueError: If inputs are empty, have mismatched lengths, contain non-finite
            values, or if y_true lacks both binary classes {0, 1}.
    """
    if isinstance(y_true, pd.Series):
        y_true_arr = y_true.to_numpy()
    elif isinstance(y_true, (list, tuple, np.ndarray)):
        y_true_arr = np.asarray(y_true)
    else:
        raise TypeError(f"y_true must be an array-like, got {type(y_true).__name__}.")

    if isinstance(y_score, pd.Series):
        y_score_arr = y_score.to_numpy()
    elif isinstance(y_score, (list, tuple, np.ndarray)):
        y_score_arr = np.asarray(y_score)
    else:
        raise TypeError(f"y_score must be an array-like, got {type(y_score).__name__}.")

    if y_true_arr.size == 0 or y_score_arr.size == 0:
        raise ValueError("y_true and y_score cannot be empty.")

    if y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1:
        y_true_arr = y_true_arr.ravel()
    elif y_true_arr.ndim != 1:
        raise ValueError(f"y_true must be 1-dimensional, got shape {y_true_arr.shape}.")

    if y_score_arr.ndim == 2 and y_score_arr.shape[1] == 1:
        y_score_arr = y_score_arr.ravel()
    elif y_score_arr.ndim != 1:
        raise ValueError(f"y_score must be 1-dimensional, got shape {y_score_arr.shape}.")

    if y_true_arr.size != y_score_arr.size:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_arr.size} samples, but y_score has {y_score_arr.size} samples."
        )

    # Validate finite scores
    try:
        y_score_float = y_score_arr.astype(float)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Continuous scores must be real numbers: {err}") from err

    if not np.all(np.isfinite(y_score_float)):
        raise ValueError("y_score contains non-finite (NaN or Inf) values.")

    # Validate binary labels
    try:
        y_true_float = y_true_arr.astype(float)
    except (ValueError, TypeError) as err:
        raise ValueError(f"y_true must be numeric binary values {0, 1}: {err}") from err

    unique_true = np.unique(y_true_float)
    if not set(unique_true).issubset({0.0, 1.0}):
        raise ValueError(
            f"y_true contains non-binary labels: {unique_true.tolist()}. Expected labels in {{0, 1}}."
        )

    # ROC calculation strictly requires presence of both classes 0 and 1
    if len(unique_true) < 2:
        raise ValueError(
            f"ROC metrics require both classes {{0, 1}} to be present in y_true, but found only {unique_true.tolist()}."
        )

    return y_true_arr.astype(int), y_score_float


# -----------------------------------------------------------------------------
# Core Binary Classification Evaluation Metrics
# -----------------------------------------------------------------------------

def confusion_matrix(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> np.ndarray:
    """Compute binary confusion matrix with canonical class ordering [0, 1].

    Orientation:
        Rows: Actual classes (Row 0 = Actual 0, Row 1 = Actual 1)
        Cols: Predicted classes (Col 0 = Predicted 0, Col 1 = Predicted 1)

        C = [[TN, FP],
             [FN, TP]]

        Where:
            TN: Actual 0 (Non-potable), Predicted 0 (Non-potable)
            FP: Actual 0 (Non-potable), Predicted 1 (Potable)  <-- Critical false potable risk!
            FN: Actual 1 (Potable),     Predicted 0 (Non-potable)
            TP: Actual 1 (Potable),     Predicted 1 (Potable)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.

    Returns:
        2x2 NumPy ndarray of integers [[TN, FP], [FN, TP]].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)

    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))

    return np.array([[tn, fp], [fn, tp]], dtype=int)


def accuracy_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute overall classification accuracy.

    Formula:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.

    Returns:
        Classification accuracy as a float in [0.0, 1.0].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    return float(np.mean(yt == yp))


def precision_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    pos_label: int = 1,
    zero_division: float = 0.0,
) -> float:
    """Compute binary classification precision for the specified target class.

    Formulas:
        For pos_label=1 (Potable):
            Precision_1 = TP / (TP + FP)
        For pos_label=0 (Non-potable):
            Precision_0 = TN / (TN + FN)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        pos_label: Class label considered positive (0 or 1). Default: 1.
        zero_division: Value returned when denominator is zero. Default: 0.0.

    Returns:
        Precision score as a float in [0.0, 1.0].
    """
    if pos_label not in (0, 1):
        raise ValueError(f"pos_label must be 0 or 1, got {pos_label}.")

    cm = confusion_matrix(y_true, y_pred)
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]

    if pos_label == 1:
        numerator = tp
        denominator = tp + fp
    else:
        numerator = tn
        denominator = tn + fn

    if denominator == 0:
        return float(zero_division)
    return float(numerator / denominator)


def recall_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    pos_label: int = 1,
    zero_division: float = 0.0,
) -> float:
    """Compute binary classification recall (sensitivity / true positive rate) for pos_label.

    Formulas:
        For pos_label=1 (Potable):
            Recall_1 = TP / (TP + FN)
        For pos_label=0 (Non-potable):
            Recall_0 = TN / (TN + FP)   <-- Specificity of potable detection

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        pos_label: Class label considered positive (0 or 1). Default: 1.
        zero_division: Value returned when denominator is zero. Default: 0.0.

    Returns:
        Recall score as a float in [0.0, 1.0].
    """
    if pos_label not in (0, 1):
        raise ValueError(f"pos_label must be 0 or 1, got {pos_label}.")

    cm = confusion_matrix(y_true, y_pred)
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]

    if pos_label == 1:
        numerator = tp
        denominator = tp + fn
    else:
        numerator = tn
        denominator = tn + fp

    if denominator == 0:
        return float(zero_division)
    return float(numerator / denominator)


def f1_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    pos_label: int = 1,
    zero_division: float = 0.0,
) -> float:
    """Compute harmonic mean of precision and recall (F1-score) for pos_label.

    Formula:
        F1 = 2 * (Precision * Recall) / (Precision + Recall)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        pos_label: Class label considered positive (0 or 1). Default: 1.
        zero_division: Value returned when precision + recall == 0. Default: 0.0.

    Returns:
        F1 score as a float in [0.0, 1.0].
    """
    prec = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=zero_division)
    rec = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=zero_division)

    denom = prec + rec
    if denom == 0.0:
        return float(zero_division)
    return float(2.0 * (prec * rec) / denom)


def macro_precision_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute unweighted macro-averaged precision across both binary classes.

    Formula:
        MacroPrecision = (Precision_0 + Precision_1) / 2

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro precision as a float in [0.0, 1.0].
    """
    p0 = precision_score(y_true, y_pred, pos_label=0, zero_division=zero_division)
    p1 = precision_score(y_true, y_pred, pos_label=1, zero_division=zero_division)
    return float((p0 + p1) / 2.0)


def macro_recall_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute unweighted macro-averaged recall across both binary classes.

    Formula:
        MacroRecall = (Recall_0 + Recall_1) / 2

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro recall as a float in [0.0, 1.0].
    """
    r0 = recall_score(y_true, y_pred, pos_label=0, zero_division=zero_division)
    r1 = recall_score(y_true, y_pred, pos_label=1, zero_division=zero_division)
    return float((r0 + r1) / 2.0)


def macro_f1_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute unweighted macro-averaged F1-score across both binary classes.

    Formula:
        MacroF1 = (F1_0 + F1_1) / 2

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro F1 score as a float in [0.0, 1.0].
    """
    f0 = f1_score(y_true, y_pred, pos_label=0, zero_division=zero_division)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=zero_division)
    return float((f0 + f1) / 2.0)


def balanced_accuracy_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute balanced accuracy, defined as the average of recall for each class.

    Formula:
        BalancedAccuracy = (Recall_0 + Recall_1) / 2

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.

    Returns:
        Balanced accuracy as a float in [0.0, 1.0].
    """
    return macro_recall_score(y_true, y_pred, zero_division=0.0)


# -----------------------------------------------------------------------------
# ROC-AUC and ROC Curve Evaluation
# -----------------------------------------------------------------------------

def roc_curve(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Receiver Operating Characteristic (ROC) curve coordinates and thresholds.

    Evaluates True Positive Rate (TPR) and False Positive Rate (FPR) across all
    unique continuous decision thresholds.

    Tied scores are grouped together at the same threshold boundary to produce
    proper diagonal steps in the ROC curve.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_score: Continuous model decision scores or probability estimates.

    Returns:
        Tuple of (fpr, tpr, thresholds) as 1D NumPy float arrays.
        - fpr: Increasing False Positive Rates from 0.0 to 1.0.
        - tpr: Increasing True Positive Rates from 0.0 to 1.0.
        - thresholds: Decreasing decision score thresholds.
    """
    yt, ys = _validate_score_inputs(y_true, y_score)

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))

    # Sort descending by score
    desc_order = np.argsort(ys)[::-1]
    ys_sorted = ys[desc_order]
    yt_sorted = yt[desc_order]

    # Find distinct score boundaries (indices where value changes)
    distinct_indices = np.where(ys_sorted[1:] != ys_sorted[:-1])[0]
    # Include final sample index
    threshold_idxs = np.r_[distinct_indices, yt.size - 1]

    # Cumulative TP and FP counts
    tps = np.cumsum(yt_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    # Prepend (0, 0) point with an upper threshold (max_score + 1.0)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    first_thresh = ys_sorted[0] + 1.0 if np.isfinite(ys_sorted[0]) else 1.0
    thresholds = np.r_[first_thresh, ys_sorted[threshold_idxs]]

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)

    return fpr, tpr, thresholds


def roc_auc_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute Area Under the Receiver Operating Characteristic Curve (ROC-AUC).

    Implemented manually via the exact Wilcoxon-Mann-Whitney ranking statistic
    with standard fractional (average) rank adjustment for tied scores:

        AUC = (R_1 - n_1 * (n_1 + 1) / 2) / (n_0 * n_1)

    Where:
        n_0: Count of class 0 samples (non-potable).
        n_1: Count of class 1 samples (potable).
        R_1: Sum of 1-based ranks (using average rank for ties) of positive samples.

    This formulation is mathematically equivalent to the trapezoidal area under the
    ROC curve generated by unique decision thresholds and pairwise probability:
        P(Score_pos > Score_neg) + 0.5 * P(Score_pos == Score_neg).

    Supports:
        - Logistic Regression posterior probabilities: predict_proba(X)[:, 1]
        - Random Forest uncalibrated tree-vote proportions: predict_proba(X)[:, 1]
        - SVM continuous decision scores / margins: decision_function(X)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_score: Continuous decision scores or probability estimates.

    Returns:
        ROC-AUC score as a float in [0.0, 1.0].

    Raises:
        ValueError: If y_true does not contain both class 0 and class 1.
    """
    yt, ys = _validate_score_inputs(y_true, y_score)

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))

    # Compute fractional average ranks using pure NumPy
    sorter = np.argsort(ys)
    inv = np.empty(ys.size, dtype=int)
    inv[sorter] = np.arange(ys.size)

    # Find unique values and their group start indices and counts
    _, idx_start, counts = np.unique(ys[sorter], return_index=True, return_counts=True)
    # Average 1-based rank for each contiguous group: (2 * start + count + 1) / 2
    avg_ranks = (2 * idx_start + counts + 1) / 2.0
    group_ids = np.repeat(np.arange(len(counts)), counts)
    ranks = avg_ranks[group_ids][inv]

    # Wilcoxon-Mann-Whitney U statistic
    r_pos = float(np.sum(ranks[yt == 1]))
    u_statistic = r_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = u_statistic / (n_pos * n_neg)

    return float(auc)


# -----------------------------------------------------------------------------
# Comprehensive Structured Evaluation Report
# -----------------------------------------------------------------------------

def evaluate_classification(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    y_score: Optional[Union[np.ndarray, pd.Series, list]] = None,
) -> Dict[str, Any]:
    """Generate a structured dictionary containing all baseline evaluation metrics.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        y_score: Optional continuous decision scores / probabilities for ROC-AUC.

    Returns:
        Dictionary mapping metric names to computed values:
        - "confusion_matrix": 2x2 ndarray [[TN, FP], [FN, TP]]
        - "tn": int, "fp": int, "fn": int, "tp": int
        - "accuracy": float
        - "class_0": {"precision": float, "recall": float, "f1": float, "support": int}
        - "class_1": {"precision": float, "recall": float, "f1": float, "support": int}
        - "macro_avg": {"precision": float, "recall": float, "f1": float}
        - "balanced_accuracy": float
        - "roc_auc": float (or None if y_score is omitted)
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    cm = confusion_matrix(yt, yp)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])

    acc = accuracy_score(yt, yp)

    # Class 0 metrics
    p0 = precision_score(yt, yp, pos_label=0)
    r0 = recall_score(yt, yp, pos_label=0)
    f0 = f1_score(yt, yp, pos_label=0)
    sup0 = int(np.sum(yt == 0))

    # Class 1 metrics
    p1 = precision_score(yt, yp, pos_label=1)
    r1 = recall_score(yt, yp, pos_label=1)
    f1 = f1_score(yt, yp, pos_label=1)
    sup1 = int(np.sum(yt == 1))

    # Macro metrics
    macro_p = macro_precision_score(yt, yp)
    macro_r = macro_recall_score(yt, yp)
    macro_f = macro_f1_score(yt, yp)

    bal_acc = balanced_accuracy_score(yt, yp)

    auc_val: Optional[float] = None
    if y_score is not None:
        auc_val = roc_auc_score(yt, y_score)

    return {
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "class_0": {
            "precision": p0,
            "recall": r0,
            "f1": f0,
            "support": sup0,
        },
        "class_1": {
            "precision": p1,
            "recall": r1,
            "f1": f1,
            "support": sup1,
        },
        "macro_avg": {
            "precision": macro_p,
            "recall": macro_r,
            "f1": macro_f,
        },
        "balanced_accuracy": bal_acc,
        "roc_auc": auc_val,
    }
