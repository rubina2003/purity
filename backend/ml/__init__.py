"""ML package for Purity project."""

from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    evaluate_classification,
    f1_score,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from backend.ml.random_forest import ManualRandomForest
from backend.ml.svm import ManualSVM

__all__ = [
    "ManualLogisticRegression",
    "ManualRandomForest",
    "ManualSVM",
    "confusion_matrix",
    "accuracy_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "macro_precision_score",
    "macro_recall_score",
    "macro_f1_score",
    "balanced_accuracy_score",
    "roc_curve",
    "roc_auc_score",
    "evaluate_classification",
]
