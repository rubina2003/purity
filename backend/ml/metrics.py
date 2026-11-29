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

def _validate_pos_label(pos_label: Any) -> int:
    """Validate binary pos_label, rejecting booleans and non-{0, 1} values."""
    if isinstance(pos_label, bool):
        raise TypeError(f"pos_label must be integer 0 or 1, got boolean {pos_label!r}.")
    if not isinstance(pos_label, (int, np.integer)) or int(pos_label) not in (0, 1):
        raise ValueError(f"pos_label must be 0 or 1, got {pos_label!r}.")
    return int(pos_label)


def _coerce_numeric_1d_array(
    values: Union[np.ndarray, pd.Series, list, tuple],
    name: str,
) -> np.ndarray:
    """Convert array-like input to a validated 1D finite float64 NumPy array.

    Explicitly rejects booleans, strings, bytes, None values, non-numeric objects,
    empty inputs, multidimensional arrays (other than (N, 1)), and NaN/Inf values.
    """
    if isinstance(values, pd.Series):
        if pd.api.types.is_bool_dtype(values):
            raise TypeError(f"{name} must contain numeric values, not booleans.")
        if pd.api.types.is_string_dtype(values) and values.dtype != object:
            raise TypeError(f"{name} must contain numeric values, not strings.")
        arr = values.to_numpy()
    elif isinstance(values, (list, tuple, np.ndarray)):
        arr = np.asarray(values)
    else:
        raise TypeError(f"{name} must be an array-like, got {type(values).__name__}.")

    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")

    # Reject boolean and string/bytes dtypes explicitly
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} must contain numeric values, not booleans.")
    if arr.dtype.kind in ("U", "S"):
        raise TypeError(f"{name} must contain numeric values, not strings.")

    # Inspect object arrays element-by-element to catch None, bool, str, and arbitrary objects
    if arr.dtype == object:
        cleaned = np.empty(arr.size, dtype=float)
        for idx, item in enumerate(arr):
            if item is None or item is pd.NA:
                raise ValueError(f"{name} contains missing (None/NA) values.")
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(f"{name} must contain numeric values, not booleans.")
            if isinstance(item, (str, bytes)):
                raise TypeError(f"{name} must contain numeric values, not strings.")
            if not isinstance(item, (int, float, np.integer, np.floating)):
                raise TypeError(
                    f"{name} must contain numeric values, got element of type '{type(item).__name__}'."
                )
            cleaned[idx] = float(item)
        arr_float = cleaned
    else:
        try:
            arr_float = arr.astype(float)
        except (ValueError, TypeError) as err:
            raise TypeError(f"{name} must contain numeric values: {err}") from err

    if not np.all(np.isfinite(arr_float)):
        raise ValueError(f"{name} contains non-finite (NaN or Inf) values.")

    return arr_float


def _validate_binary_targets(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and sanitize binary actual and predicted target sequences.

    Args:
        y_true: Ground truth binary target labels in {0, 1}.
        y_pred: Predicted binary class labels in {0, 1}.

    Returns:
        Tuple of validated 1D NumPy arrays (y_true_arr, y_pred_arr) of dtype int.

    Raises:
        TypeError: If inputs are of unsupported types or contain strings/booleans.
        ValueError: If inputs are empty, have mismatched lengths, contain None/NaN/Inf,
            or contain values other than binary labels {0, 1}.
    """
    y_true_float = _coerce_numeric_1d_array(y_true, "y_true")
    y_pred_float = _coerce_numeric_1d_array(y_pred, "y_pred")

    if y_true_float.size != y_pred_float.size:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_float.size} samples, but y_pred has {y_pred_float.size} samples."
        )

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

    return y_true_float.astype(int), y_pred_float.astype(int)


def _validate_score_inputs(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate ground truth binary labels and continuous model scores.

    Args:
        y_true: Ground truth binary target labels in {0, 1}.
        y_score: Continuous decision scores or probability estimates (may be negative/unbounded).

    Returns:
        Tuple of validated 1D NumPy arrays (y_true_arr, y_score_arr).

    Raises:
        TypeError: If inputs are of unsupported types or contain strings/booleans.
        ValueError: If inputs are empty, have mismatched lengths, contain None/NaN/Inf,
            or if y_true lacks both binary classes {0, 1}.
    """
    y_true_float = _coerce_numeric_1d_array(y_true, "y_true")
    y_score_float = _coerce_numeric_1d_array(y_score, "y_score")

    if y_true_float.size != y_score_float.size:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_float.size} samples, but y_score has {y_score_float.size} samples."
        )

    unique_true = np.unique(y_true_float)
    if not set(unique_true).issubset({0.0, 1.0}):
        raise ValueError(
            f"y_true contains non-binary labels: {unique_true.tolist()}. Expected labels in {{0, 1}}."
        )

    # Ranking curves (ROC / PR) strictly require presence of both classes 0 and 1
    if len(unique_true) < 2:
        raise ValueError(
            f"Ranking curve metrics require both classes {{0, 1}} to be present in y_true, "
            f"but found only {unique_true.tolist()}."
        )

    return y_true_float.astype(int), y_score_float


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
    pos_label = _validate_pos_label(pos_label)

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
    pos_label = _validate_pos_label(pos_label)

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


def specificity_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute binary classification specificity (True Negative Rate / Class 0 Recall).

    Formula:
        Specificity = TN / (TN + FP)

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned when TN + FP == 0. Default: 0.0.

    Returns:
        Specificity as a float in [0.0, 1.0].
    """
    return recall_score(y_true, y_pred, pos_label=0, zero_division=zero_division)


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
    pos_label = _validate_pos_label(pos_label)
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
    """Compute unweighted macro-averaged precision across active binary class labels.

    Class-label convention:
        Averages per-class precision over the union of classes appearing in
        y_true or y_pred: L = unique(y_true) U unique(y_pred).
        - For standard two-class datasets (both 0 and 1 present): (Precision_0 + Precision_1) / 2.
        - For single-class y_true with all-correct predictions (L has 1 class): equals that class's precision (1.0).
        - For single-class y_true with false predictions of the absent class (L = {0, 1}):
          includes the absent class (precision 0.0) to penalize spurious predictions.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro precision as a float in [0.0, 1.0].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    active_labels = np.union1d(np.unique(yt), np.unique(yp))
    scores = [
        precision_score(yt, yp, pos_label=int(lbl), zero_division=zero_division)
        for lbl in active_labels
    ]
    return float(np.mean(scores))


def macro_recall_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute unweighted macro-averaged recall across active binary class labels.

    Class-label convention:
        Averages per-class recall over the union of classes appearing in
        y_true or y_pred: L = unique(y_true) U unique(y_pred).
        - For standard two-class datasets (both 0 and 1 present): (Recall_0 + Recall_1) / 2.
        - For single-class y_true with all-correct predictions (L has 1 class): returns 1.0.
        - For single-class y_true with false predictions of the absent class (L = {0, 1}):
          includes the absent class (recall zero_division) alongside the present class.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro recall as a float in [0.0, 1.0].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    active_labels = np.union1d(np.unique(yt), np.unique(yp))
    scores = [
        recall_score(yt, yp, pos_label=int(lbl), zero_division=zero_division)
        for lbl in active_labels
    ]
    return float(np.mean(scores))


def macro_f1_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    zero_division: float = 0.0,
) -> float:
    """Compute unweighted macro-averaged F1-score across active binary class labels.

    Class-label convention:
        Averages per-class F1 over the union of classes appearing in
        y_true or y_pred: L = unique(y_true) U unique(y_pred).
        - For standard two-class datasets (both 0 and 1 present): (F1_0 + F1_1) / 2.
        - For single-class y_true with all-correct predictions (L has 1 class): returns 1.0.
        - For single-class y_true with false predictions of the absent class (L = {0, 1}):
          averages across both labels so false predictions reduce macro F1.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        zero_division: Value returned for undefined divisions. Default: 0.0.

    Returns:
        Macro F1 score as a float in [0.0, 1.0].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    active_labels = np.union1d(np.unique(yt), np.unique(yp))
    scores = [
        f1_score(yt, yp, pos_label=int(lbl), zero_division=zero_division)
        for lbl in active_labels
    ]
    return float(np.mean(scores))


def balanced_accuracy_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute balanced accuracy, defined as the mean recall over classes present in y_true.

    Single-class convention:
        Averages per-class recall strictly over classes actually present in y_true
        (present_classes = unique(y_true)):
        - When both classes {0, 1} are present in y_true: (Recall_0 + Recall_1) / 2.
        - When only one class c is present in y_true: returns Recall_c (proportion of
          ground-truth samples correctly predicted as class c), avoiding artificial
          halving by an absent class.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.

    Returns:
        Balanced accuracy as a float in [0.0, 1.0].
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    present_true_classes = np.unique(yt)
    recalls = [
        recall_score(yt, yp, pos_label=int(cls), zero_division=0.0)
        for cls in present_true_classes
    ]
    return float(np.mean(recalls))


def matthews_corrcoef(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute the Matthews Correlation Coefficient (MCC) for binary classification.

    Formula:
        MCC = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))

    Ranges from -1.0 (total disagreement) through 0.0 (no better than random or
    degenerate single-class prediction) to +1.0 (perfect prediction). If any term
    in the denominator is zero, returns 0.0 by standard convention.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.

    Returns:
        Matthews Correlation Coefficient as a float in [-1.0, 1.0].
    """
    cm = confusion_matrix(y_true, y_pred)
    tn = float(cm[0, 0])
    fp = float(cm[0, 1])
    fn = float(cm[1, 0])
    tp = float(cm[1, 1])

    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq <= 0.0:
        return 0.0
    return float((tp * tn - fp * fn) / np.sqrt(denom_sq))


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

    # Prepend (0, 0) point with +inf threshold (strictly greater than every finite score)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, ys_sorted[threshold_idxs]]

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
# Precision-Recall Curve and Stepwise Average Precision
# -----------------------------------------------------------------------------

def precision_recall_curve(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Precision-Recall curve pairs across all unique score thresholds.

    Tied scores are grouped together at the same threshold boundary so every distinct
    threshold evaluates exact cumulative TP and FP counts.

    Output ordering follows the standard convention:
    - thresholds: Strictly increasing unique decision thresholds of length K.
    - precision: Precision values at each threshold, with final anchor 1.0 (length K + 1).
    - recall: Non-increasing recall values from 1.0 down to final anchor 0.0 (length K + 1).

    Args:
        y_true: Ground truth binary target labels {0, 1} (both classes must be present).
        y_score: Continuous decision scores or probability estimates (supports negative/unbounded scores).

    Returns:
        Tuple of (precision, recall, thresholds) as 1D NumPy float arrays.
    """
    yt, ys = _validate_score_inputs(y_true, y_score)
    n_pos = int(np.sum(yt == 1))

    # Sort descending by score
    desc_order = np.argsort(ys)[::-1]
    ys_sorted = ys[desc_order]
    yt_sorted = yt[desc_order]

    # Group tied scores at distinct score boundaries
    distinct_indices = np.where(ys_sorted[1:] != ys_sorted[:-1])[0]
    threshold_idxs = np.r_[distinct_indices, yt.size - 1]

    tps = np.cumsum(yt_sorted)[threshold_idxs]
    predicted_pos = 1 + threshold_idxs

    prec_desc = tps / predicted_pos.astype(float)
    rec_desc = tps / float(n_pos)
    thresh_desc = ys_sorted[threshold_idxs]

    # Reverse to ascending thresholds / descending recall, and append terminal (P=1.0, R=0.0)
    precision = np.r_[prec_desc[::-1], 1.0]
    recall = np.r_[rec_desc[::-1], 0.0]
    thresholds = thresh_desc[::-1]

    return precision, recall, thresholds


def average_precision_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_score: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute stepwise Average Precision (AP) from the Precision-Recall curve.

    Formula (stepwise Riemann sum without linear interpolation):
        AP = sum_{n} (R_n - R_{n-1}) * P_n

    Where (P_n, R_n) are the precision and recall at the n-th distinct score threshold
    ordered from highest score to lowest score (with R_0 = 0).

    Note on distinction from trapezoidal PR-AUC:
        Stepwise Average Precision avoids linear interpolation between precision-recall
        points, which is known to overestimate area under PR curves when precision varies
        non-linearly across recall intervals. Tied scores are grouped at identical threshold
        boundaries via precision_recall_curve().

    Args:
        y_true: Ground truth binary target labels {0, 1} (both classes must be present).
        y_score: Continuous decision scores or probability estimates (e.g. LR probabilities,
                 SVM margins, or RF tree-vote proportions).

    Returns:
        Average Precision score as a float in [0.0, 1.0].
    """
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # recall is non-increasing from 1.0 -> 0.0, so -np.diff(recall) >= 0 is delta_R
    ap = -np.sum(np.diff(recall) * precision[:-1])
    return float(ap)


# -----------------------------------------------------------------------------
# Comprehensive Structured Evaluation Report
# -----------------------------------------------------------------------------

def evaluate_classification(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    y_score: Optional[Union[np.ndarray, pd.Series, list]] = None,
) -> Dict[str, Any]:
    """Generate a structured dictionary containing all baseline and extended evaluation metrics.

    Args:
        y_true: Ground truth binary target labels {0, 1}.
        y_pred: Predicted binary class labels {0, 1}.
        y_score: Optional continuous decision scores / probabilities for ROC-AUC & Average Precision.

    Returns:
        Dictionary mapping metric names to computed values:
        - "confusion_matrix": 2x2 ndarray [[TN, FP], [FN, TP]]
        - "tn": int, "fp": int, "fn": int, "tp": int
        - "accuracy": float
        - "specificity": float
        - "class_0": {"precision": float, "recall": float, "f1": float, "support": int}
        - "class_1": {"precision": float, "recall": float, "f1": float, "support": int}
        - "macro_avg": {"precision": float, "recall": float, "f1": float}
        - "balanced_accuracy": float
        - "mcc": float
        - "roc_auc": float (or None if y_score is omitted)
        - "average_precision": float (or None if y_score is omitted)
    """
    yt, yp = _validate_binary_targets(y_true, y_pred)
    cm = confusion_matrix(yt, yp)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])

    acc = accuracy_score(yt, yp)
    spec = specificity_score(yt, yp)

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
    mcc_val = matthews_corrcoef(yt, yp)

    auc_val: Optional[float] = None
    ap_val: Optional[float] = None
    if y_score is not None:
        auc_val = roc_auc_score(yt, y_score)
        ap_val = average_precision_score(yt, y_score)

    return {
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "specificity": spec,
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
        "mcc": mcc_val,
        "roc_auc": auc_val,
        "average_precision": ap_val,
    }
