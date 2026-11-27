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
from backend.ml.serialization import (
    build_and_persist_final_models,
    create_manifest,
    deserialize_logistic_regression,
    deserialize_preprocessing,
    deserialize_random_forest,
    deserialize_svm,
    load_final_model_bundle,
    load_manifest,
    serialize_logistic_regression,
    serialize_preprocessing,
    serialize_random_forest,
    serialize_svm,
)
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
    "serialize_preprocessing",
    "deserialize_preprocessing",
    "serialize_logistic_regression",
    "deserialize_logistic_regression",
    "serialize_svm",
    "deserialize_svm",
    "serialize_random_forest",
    "deserialize_random_forest",
    "create_manifest",
    "load_manifest",
    "load_final_model_bundle",
    "build_and_persist_final_models",
]
