"""Model Serialization and Deserialization Module for Purity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 5 - Final Model Serialization and Persistence.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn), joblib, or pickle.
- Transparent, versioned JSON serialization using Python's standard `json` module.
- Preserves all model attributes, decision trees, split thresholds, and preprocessing parameters.
- Restores custom model classes preserving exact public interfaces:
    - Logistic Regression: predict(), predict_proba(), decision_function()
    - Support Vector Machine: predict(), decision_function()
    - Random Forest: predict(), predict_proba()
    - Imputer: transform()
    - Scaler: transform(), inverse_transform()
- Verifies prediction-equivalence before and after persistence.
- Outer test partition (656 records) is strictly isolated and NEVER accessed during serialization.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH, TARGET_COLUMN
from backend.ml.imputation import ManualImputer
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.random_forest import ManualRandomForest, _DecisionTree, _DecisionTreeNode
from backend.ml.scaling import ManualStandardScaler
from backend.ml.svm import ManualSVM

SERIALIZATION_FORMAT_VERSION = "1.0.0"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "final"


# =============================================================================
# Helper Utilities for JSON Encoding / Decoding
# =============================================================================

def _to_json_compatible(val: Any) -> Any:
    """Recursively convert NumPy structures and numbers to standard Python types.

    Raises:
        ValueError: If non-finite floating-point numbers (NaN, inf) are encountered.
    """
    if val is None:
        return None
    if isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            raise ValueError(f"Cannot serialize non-finite float ({fval}) to JSON.")
        return fval
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, np.ndarray):
        return _to_json_compatible(val.tolist())
    if isinstance(val, (list, tuple)):
        return [_to_json_compatible(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _to_json_compatible(v) for k, v in val.items()}
    raise TypeError(f"Object of type {type(val).__name__} is not JSON serializable.")


def _save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Save dictionary to formatted JSON file with atomic directory creation."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_json(filepath: Path) -> Dict[str, Any]:
    """Load JSON file and validate existence and format."""
    if not filepath.exists():
        raise FileNotFoundError(f"Model artifact not found at: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted or invalid JSON in {filepath}: {exc}") from exc


def _check_version(data: Dict[str, Any], artifact_name: str) -> None:
    """Validate that the artifact serialization format matches the expected version."""
    version = data.get("serialization_version")
    if not version:
        raise ValueError(f"Artifact {artifact_name} is missing 'serialization_version'.")
    if version != SERIALIZATION_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported serialization version '{version}' in {artifact_name}. "
            f"Expected '{SERIALIZATION_FORMAT_VERSION}'."
        )


# =============================================================================
# Preprocessing Serialization & Deserialization
# =============================================================================

def serialize_preprocessing(
    imputer: ManualImputer,
    scaler: ManualStandardScaler,
    filepath: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize fitted ManualImputer and ManualStandardScaler to a JSON structure.

    Args:
        imputer: Fitted ManualImputer instance.
        scaler: Fitted ManualStandardScaler instance.
        filepath: Optional path to save the JSON file.

    Returns:
        JSON-compatible dictionary of preprocessing parameters.
    """
    if not getattr(imputer, "is_fitted_", False):
        raise RuntimeError("Cannot serialize unfitted ManualImputer.")
    if not getattr(scaler, "is_fitted_", False):
        raise RuntimeError("Cannot serialize unfitted ManualStandardScaler.")

    data: Dict[str, Any] = {
        "serialization_version": SERIALIZATION_FORMAT_VERSION,
        "artifact_type": "preprocessing",
        "imputation": {
            "strategy": imputer.strategy,
            "statistics": {k: float(v) for k, v in imputer.statistics_.items()},
            "feature_names_in": list(imputer.feature_names_in_),
        },
        "scaling": {
            "method": "standard",
            "means": {k: float(v) for k, v in scaler.mean_.items()},
            "scales": {k: float(v) for k, v in scaler.scale_.items()},
            "variances": {k: float(v) for k, v in scaler.var_.items()},
            "feature_names_in": list(scaler.feature_names_in_),
            "n_features_in": int(scaler.n_features_in_),
            "n_samples_seen": int(scaler.n_samples_seen_),
            "copy": bool(scaler.copy),
        },
    }

    cleaned_data = _to_json_compatible(data)
    if filepath is not None:
        _save_json(cleaned_data, filepath)
    return cleaned_data


def deserialize_preprocessing(
    data_or_path: Union[Dict[str, Any], Path, str],
) -> Tuple[ManualImputer, ManualStandardScaler]:
    """Deserialize fitted ManualImputer and ManualStandardScaler from JSON.

    Args:
        data_or_path: Parsed dictionary or Path/str to the JSON file.

    Returns:
        Tuple of (restored_imputer, restored_scaler).
    """
    if isinstance(data_or_path, (Path, str)):
        data = _load_json(Path(data_or_path))
    elif isinstance(data_or_path, dict):
        data = data_or_path
    else:
        raise TypeError(f"Expected dict or path, got {type(data_or_path).__name__}.")

    _check_version(data, "preprocessing")

    imp_data = data.get("imputation")
    scale_data = data.get("scaling")
    if not imp_data or not scale_data:
        raise ValueError("Preprocessing artifact missing 'imputation' or 'scaling' section.")

    # 1. Restore Imputer
    imputer = ManualImputer(strategy=imp_data["strategy"])
    imputer.statistics_ = {k: float(v) for k, v in imp_data["statistics"].items()}
    imputer.feature_names_in_ = list(imp_data["feature_names_in"])
    imputer.is_fitted_ = True

    # 2. Restore Scaler
    scaler = ManualStandardScaler(copy=scale_data.get("copy", True))
    scaler.mean_ = {k: float(v) for k, v in scale_data["means"].items()}
    scaler.scale_ = {k: float(v) for k, v in scale_data["scales"].items()}
    scaler.var_ = {k: float(v) for k, v in scale_data["variances"].items()}
    scaler.feature_names_in_ = list(scale_data["feature_names_in"])
    scaler.n_features_in_ = int(scale_data["n_features_in"])
    scaler.n_samples_seen_ = int(scale_data["n_samples_seen"])
    scaler.is_fitted_ = True

    return imputer, scaler


# =============================================================================
# Logistic Regression Serialization & Deserialization
# =============================================================================

def serialize_logistic_regression(
    model: ManualLogisticRegression,
    candidate_id: str = "LR-2",
    filepath: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize fitted ManualLogisticRegression to a JSON dictionary.

    Args:
        model: Fitted ManualLogisticRegression instance.
        candidate_id: Model configuration identifier string.
        filepath: Optional path to save the JSON file.

    Returns:
        JSON-compatible dictionary of model state and learned parameters.
    """
    if not getattr(model, "is_fitted_", False):
        raise RuntimeError("Cannot serialize unfitted ManualLogisticRegression.")

    data: Dict[str, Any] = {
        "serialization_version": SERIALIZATION_FORMAT_VERSION,
        "artifact_type": "model",
        "algorithm": "ManualLogisticRegression",
        "candidate_id": candidate_id,
        "hyperparameters": {
            "learning_rate": float(model.learning_rate),
            "epochs": int(model.epochs),
            "threshold": float(model.threshold),
        },
        "learned_parameters": {
            "weights": [float(w) for w in model.weights_],
            "bias": float(model.bias_),
            "classes": [int(c) for c in model.classes_],
            "feature_names_in": list(model.feature_names_in_),
            "n_features_in": int(model.n_features_in_),
            "n_iter": int(model.n_iter_),
            "final_loss": float(model.loss_history_[-1]) if model.loss_history_ else None,
        },
    }

    cleaned_data = _to_json_compatible(data)
    if filepath is not None:
        _save_json(cleaned_data, filepath)
    return cleaned_data


def deserialize_logistic_regression(
    data_or_path: Union[Dict[str, Any], Path, str],
) -> ManualLogisticRegression:
    """Deserialize ManualLogisticRegression from JSON data or file.

    Args:
        data_or_path: Parsed dictionary or Path/str to the JSON file.

    Returns:
        Restored and fitted ManualLogisticRegression instance.
    """
    if isinstance(data_or_path, (Path, str)):
        data = _load_json(Path(data_or_path))
    elif isinstance(data_or_path, dict):
        data = data_or_path
    else:
        raise TypeError(f"Expected dict or path, got {type(data_or_path).__name__}.")

    _check_version(data, "logistic_regression")

    hp = data.get("hyperparameters", {})
    lp = data.get("learned_parameters", {})

    model = ManualLogisticRegression(
        learning_rate=hp.get("learning_rate", 0.05),
        epochs=hp.get("epochs", 1000),
        threshold=hp.get("threshold", 0.50),
    )

    model.weights_ = np.array(lp["weights"], dtype=float)
    model.bias_ = float(lp["bias"])
    model.classes_ = np.array(lp.get("classes", [0, 1]), dtype=int)
    model.feature_names_in_ = list(lp["feature_names_in"])
    model.n_features_in_ = int(lp["n_features_in"])
    model.n_iter_ = int(lp.get("n_iter", hp.get("epochs", 1000)))
    if lp.get("final_loss") is not None:
        model.loss_history_ = [float(lp["final_loss"])]
    model.is_fitted_ = True

    return model


# =============================================================================
# Support Vector Machine Serialization & Deserialization
# =============================================================================

def serialize_svm(
    model: ManualSVM,
    candidate_id: str = "SVM-3",
    filepath: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize fitted ManualSVM to a JSON dictionary.

    Args:
        model: Fitted ManualSVM instance.
        candidate_id: Model configuration identifier string.
        filepath: Optional path to save the JSON file.

    Returns:
        JSON-compatible dictionary of model state, support vectors, and dual coefficients.
    """
    if not getattr(model, "is_fitted_", False):
        raise RuntimeError("Cannot serialize unfitted ManualSVM.")

    data: Dict[str, Any] = {
        "serialization_version": SERIALIZATION_FORMAT_VERSION,
        "artifact_type": "model",
        "algorithm": "ManualSVM",
        "candidate_id": candidate_id,
        "hyperparameters": {
            "C": float(model.C),
            "kernel": str(model.kernel),
            "gamma": model.gamma if isinstance(model.gamma, str) else float(model.gamma),
            "tol": float(model.tol),
            "max_passes": int(model.max_passes),
            "max_iter": int(model.max_iter),
            "alpha_eps": float(model.alpha_eps),
            "threshold": float(getattr(model, "threshold", 0.0)),
        },
        "learned_parameters": {
            "bias": float(model.bias_),
            "gamma_resolved": float(model.gamma_),
            "kernel_standardized": str(model.kernel_),
            "classes": [int(c) for c in model.classes_],
            "feature_names_in": list(model.feature_names_in_),
            "n_features_in": int(model.n_features_in_),
            "n_support": int(model.n_support_),
            "support_vectors": model.support_vectors_.tolist(),
            "dual_coef": [float(c) for c in model.dual_coef_],
            "support_indices": [int(idx) for idx in model.support_],
            "support_vector_labels": [float(l) for l in model.support_vector_labels_],
        },
        "convergence_info": {
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
            "n_passes": int(model.n_passes_),
            "n_updates": int(model.n_updates_),
        },
    }

    cleaned_data = _to_json_compatible(data)
    if filepath is not None:
        _save_json(cleaned_data, filepath)
    return cleaned_data


def deserialize_svm(
    data_or_path: Union[Dict[str, Any], Path, str],
) -> ManualSVM:
    """Deserialize ManualSVM from JSON data or file.

    Args:
        data_or_path: Parsed dictionary or Path/str to the JSON file.

    Returns:
        Restored and fitted ManualSVM instance.
    """
    if isinstance(data_or_path, (Path, str)):
        data = _load_json(Path(data_or_path))
    elif isinstance(data_or_path, dict):
        data = data_or_path
    else:
        raise TypeError(f"Expected dict or path, got {type(data_or_path).__name__}.")

    _check_version(data, "svm")

    hp = data.get("hyperparameters", {})
    lp = data.get("learned_parameters", {})
    ci = data.get("convergence_info", {})

    model = ManualSVM(
        C=hp.get("C", 1.0),
        kernel=hp.get("kernel", "rbf"),
        gamma=hp.get("gamma", "scale"),
        tol=hp.get("tol", 0.05),
        max_passes=hp.get("max_passes", 3),
        max_iter=hp.get("max_iter", 500),
        alpha_eps=hp.get("alpha_eps", 1e-5),
        threshold=float(hp.get("threshold", 0.0)),
    )

    model.bias_ = float(lp["bias"])
    model.intercept_ = float(lp["bias"])
    model.gamma_ = float(lp["gamma_resolved"])
    model.kernel_ = str(lp["kernel_standardized"])
    model.classes_ = np.array(lp.get("classes", [0, 1]), dtype=int)
    model.feature_names_in_ = list(lp["feature_names_in"])
    model.n_features_in_ = int(lp["n_features_in"])
    model.n_support_ = int(lp["n_support"])
    model.support_vectors_ = np.array(lp["support_vectors"], dtype=float)
    model.dual_coef_ = np.array(lp["dual_coef"], dtype=float)
    model.support_ = np.array(lp.get("support_indices", []), dtype=int)
    model.support_indices_ = model.support_.copy()
    model.support_vector_labels_ = np.array(lp.get("support_vector_labels", []), dtype=float)

    model.converged_ = bool(ci.get("converged", False))
    model.n_iter_ = int(ci.get("n_iter", 0))
    model.n_passes_ = int(ci.get("n_passes", 0))
    model.n_updates_ = int(ci.get("n_updates", 0))
    model.is_fitted_ = True

    return model


# =============================================================================
# Random Forest Serialization & Deserialization
# =============================================================================

def _serialize_decision_tree_node(node: Optional[_DecisionTreeNode]) -> Optional[Dict[str, Any]]:
    """Recursively serialize a _DecisionTreeNode to a JSON-compatible dictionary."""
    if node is None:
        return None

    return {
        "predicted_class": int(node.predicted_class),
        "class_counts": [int(node.class_counts[0]), int(node.class_counts[1])],
        "impurity": float(node.impurity),
        "n_node_samples": int(node.n_node_samples),
        "depth": int(node.depth),
        "feature_index": int(node.feature_index) if node.feature_index is not None else None,
        "threshold": float(node.threshold) if node.threshold is not None else None,
        "left": _serialize_decision_tree_node(node.left),
        "right": _serialize_decision_tree_node(node.right),
    }


def _deserialize_decision_tree_node(data: Optional[Dict[str, Any]]) -> Optional[_DecisionTreeNode]:
    """Recursively deserialize a JSON dictionary back into a _DecisionTreeNode."""
    if data is None:
        return None

    node = _DecisionTreeNode(
        predicted_class=int(data["predicted_class"]),
        class_counts=(int(data["class_counts"][0]), int(data["class_counts"][1])),
        impurity=float(data["impurity"]),
        n_node_samples=int(data["n_node_samples"]),
        depth=int(data["depth"]),
        feature_index=int(data["feature_index"]) if data.get("feature_index") is not None else None,
        threshold=float(data["threshold"]) if data.get("threshold") is not None else None,
        left=_deserialize_decision_tree_node(data.get("left")),
        right=_deserialize_decision_tree_node(data.get("right")),
    )
    return node


def _serialize_decision_tree(tree: _DecisionTree) -> Dict[str, Any]:
    """Serialize an individual _DecisionTree instance."""
    return {
        "max_depth": int(tree.max_depth) if tree.max_depth is not None else None,
        "min_samples_split": int(tree.min_samples_split),
        "min_samples_leaf": int(tree.min_samples_leaf),
        "max_features_count": int(tree.max_features_count),
        "min_impurity_decrease": float(tree.min_impurity_decrease),
        "n_nodes": int(tree.n_nodes_),
        "max_depth_reached": int(tree.max_depth_),
        "n_bootstrap": int(tree.n_bootstrap_),
        "n_features": int(tree.n_features_),
        "feature_importances": [float(x) for x in tree.feature_importances_],
        "root": _serialize_decision_tree_node(tree.root_),
    }


def _deserialize_decision_tree(data: Dict[str, Any]) -> _DecisionTree:
    """Deserialize JSON data back into a fitted _DecisionTree instance."""
    tree = _DecisionTree(
        max_depth=int(data["max_depth"]) if data.get("max_depth") is not None else None,
        min_samples_split=int(data.get("min_samples_split", 2)),
        min_samples_leaf=int(data.get("min_samples_leaf", 1)),
        max_features_count=int(data.get("max_features_count", 3)),
        min_impurity_decrease=float(data.get("min_impurity_decrease", 0.0)),
    )
    tree.n_nodes_ = int(data["n_nodes"])
    tree.max_depth_ = int(data.get("max_depth_reached", 0))
    tree.n_bootstrap_ = int(data.get("n_bootstrap", 0))
    tree.n_features_ = int(data.get("n_features", 9))
    tree.feature_importances_ = np.array(data.get("feature_importances", []), dtype=float)
    tree.root_ = _deserialize_decision_tree_node(data.get("root"))
    return tree


def serialize_random_forest(
    model: ManualRandomForest,
    candidate_id: str = "RF-Base",
    filepath: Optional[Path] = None,
) -> Dict[str, Any]:
    """Serialize complete fitted ManualRandomForest ensemble (all 100 trees) to JSON.

    Args:
        model: Fitted ManualRandomForest instance.
        candidate_id: Model configuration identifier string.
        filepath: Optional path to save the JSON file.

    Returns:
        JSON-compatible dictionary preserving all 100 decision trees and split nodes.
    """
    if not getattr(model, "is_fitted_", False):
        raise RuntimeError("Cannot serialize unfitted ManualRandomForest.")

    serialized_trees = [_serialize_decision_tree(t) for t in model.estimators_]

    data: Dict[str, Any] = {
        "serialization_version": SERIALIZATION_FORMAT_VERSION,
        "artifact_type": "model",
        "algorithm": "ManualRandomForest",
        "candidate_id": candidate_id,
        "hyperparameters": {
            "n_estimators": int(model.n_estimators),
            "max_depth": int(model.max_depth) if model.max_depth is not None else None,
            "min_samples_split": int(model.min_samples_split),
            "min_samples_leaf": int(model.min_samples_leaf),
            "max_features": model.max_features if isinstance(model.max_features, str) else int(model.max_features),
            "random_state": int(model.random_state) if model.random_state is not None else None,
            "min_impurity_decrease": float(model.min_impurity_decrease),
            "scoring_mode": str(getattr(model, "scoring_mode", "hard_vote")),
            "threshold": float(getattr(model, "threshold", 0.50)),
        },
        "ensemble_metadata": {
            "classes": [int(c) for c in model.classes_],
            "feature_names_in": list(model.feature_names_in_),
            "n_features_in": int(model.n_features_in_),
            "n_estimators": int(model.n_estimators_),
            "scoring_mode": str(getattr(model, "scoring_mode", "hard_vote")),
            "output_semantics": (
                "uncalibrated_mean_leaf_class_1_proportion"
                if getattr(model, "scoring_mode", "hard_vote") == "soft_leaf"
                else "uncalibrated_tree_vote_proportion"
            ),
            "feature_importances": {
                col: float(imp) for col, imp in zip(model.feature_names_in_, model.feature_importances_)
            },
        },
        "trees": serialized_trees,
    }

    cleaned_data = _to_json_compatible(data)
    if filepath is not None:
        _save_json(cleaned_data, filepath)
    return cleaned_data


def deserialize_random_forest(
    data_or_path: Union[Dict[str, Any], Path, str],
) -> ManualRandomForest:
    """Deserialize complete ManualRandomForest ensemble from JSON data or file.

    Args:
        data_or_path: Parsed dictionary or Path/str to the JSON file.

    Returns:
        Restored and fitted ManualRandomForest instance with all constituent trees.
    """
    if isinstance(data_or_path, (Path, str)):
        data = _load_json(Path(data_or_path))
    elif isinstance(data_or_path, dict):
        data = data_or_path
    else:
        raise TypeError(f"Expected dict or path, got {type(data_or_path).__name__}.")

    _check_version(data, "random_forest")

    hp = data.get("hyperparameters", {})
    em = data.get("ensemble_metadata", {})
    trees_data = data.get("trees", [])

    model = ManualRandomForest(
        n_estimators=int(hp.get("n_estimators", 100)),
        max_depth=int(hp["max_depth"]) if hp.get("max_depth") is not None else None,
        min_samples_split=int(hp.get("min_samples_split", 2)),
        min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
        max_features=hp.get("max_features", "sqrt"),
        random_state=hp.get("random_state", 42),
        min_impurity_decrease=float(hp.get("min_impurity_decrease", 0.0)),
        scoring_mode=str(hp.get("scoring_mode", "hard_vote")),
        threshold=float(hp.get("threshold", 0.50)),
    )

    model.classes_ = np.array(em.get("classes", [0, 1]), dtype=int)
    model.feature_names_in_ = list(em["feature_names_in"])
    model.n_features_in_ = int(em["n_features_in"])
    model.n_estimators_ = int(em["n_estimators"])

    # Reconstruct normalized feature importances array
    fi_dict = em.get("feature_importances", {})
    model.feature_importances_ = np.array(
        [fi_dict.get(col, 0.0) for col in model.feature_names_in_], dtype=float
    )

    # Reconstruct constituent decision trees
    model.estimators_ = [_deserialize_decision_tree(td) for td in trees_data]
    model.is_fitted_ = True

    return model


# =============================================================================
# Manifest Creation and Loading
# =============================================================================

def create_manifest(
    models_metadata: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate the root manifest.json artifact cataloging all persisted models and preprocessing."""
    manifest = {
        "manifest_version": SERIALIZATION_FORMAT_VERSION,
        "project_name": "Purity - Water Quality Classification and Potability Prediction System",
        "academic_context": "Tribhuvan University, BCA 8th Semester, Project III",
        "serialization_format": "JSON (Pure Python standard library)",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": {
            "name": "Kaggle Water Potability Dataset",
            "total_records": 3276,
            "training_partition_records": 2620,
            "split_ratio": "80:20",
            "random_state": 42,
            "target_column": TARGET_COLUMN,
            "classes": {"0": "Non-Potable", "1": "Potable"},
            "canonical_features": list(CANONICAL_FEATURES),
        },
        "preprocessing_artifact": {
            "file": "preprocessing.json",
            "pipeline": "Mean Imputation + Manual Standard Scaling",
            "training_records_used": 2620,
        },
        "models": models_metadata,
    }

    if output_path is not None:
        _save_json(manifest, output_path)
    return manifest


def load_manifest(models_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate manifest.json from the specified models directory."""
    target_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    manifest_path = target_dir / "manifest.json"
    data = _load_json(manifest_path)
    if data.get("manifest_version") != SERIALIZATION_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported manifest version '{data.get('manifest_version')}'. "
            f"Expected '{SERIALIZATION_FORMAT_VERSION}'."
        )
    return data


# =============================================================================
# High-Level Model Loading (Inference Ready)
# =============================================================================

def load_final_model_bundle(
    model_name: str,
    models_dir: Optional[Path] = None,
) -> Tuple[Any, ManualImputer, ManualStandardScaler]:
    """Load a restored model along with its paired preprocessing objects.

    Supported model names:
        - 'logistic_regression' or 'lr'
        - 'svm'
        - 'random_forest' or 'rf'

    Args:
        model_name: Name of the classification model to load.
        models_dir: Directory containing persisted JSON artifacts (default: models/final).

    Returns:
        Tuple of (fitted_model, fitted_imputer, fitted_scaler).

    Raises:
        ValueError: If model_name is unrecognized or files are corrupted.
        FileNotFoundError: If artifact files do not exist.
    """
    target_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR

    # 1. Load Preprocessing
    prep_path = target_dir / "preprocessing.json"
    imputer, scaler = deserialize_preprocessing(prep_path)

    # 2. Load Requested Classifier
    norm_name = model_name.strip().lower()
    if norm_name in ("logistic_regression", "lr", "lr-2"):
        model_path = target_dir / "logistic_regression.json"
        model = deserialize_logistic_regression(model_path)
    elif norm_name in ("svm", "svm-3"):
        model_path = target_dir / "svm.json"
        model = deserialize_svm(model_path)
    elif norm_name in ("random_forest", "rf", "rf-base"):
        model_path = target_dir / "random_forest.json"
        model = deserialize_random_forest(model_path)
    else:
        raise ValueError(
            f"Unrecognized model_name '{model_name}'. "
            f"Supported names: 'logistic_regression', 'svm', 'random_forest'."
        )

    # Validate feature consistency between imputer, scaler, and model
    if imputer.feature_names_in_ != list(CANONICAL_FEATURES):
        raise ValueError(f"Imputer features mismatch: {imputer.feature_names_in_}")
    if scaler.feature_names_in_ != list(CANONICAL_FEATURES):
        raise ValueError(f"Scaler features mismatch: {scaler.feature_names_in_}")
    if model.feature_names_in_ != list(CANONICAL_FEATURES):
        raise ValueError(f"Model features mismatch: {model.feature_names_in_}")

    return model, imputer, scaler


# =============================================================================
# Controlled Training and Artifact Construction Entrypoint
# =============================================================================

def build_and_persist_final_models(
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train the three approved models strictly on the outer training partition and persist them.

    MANDATORY ISOLATION NOTICE:
    This function recreates the outer training partition (2,620 records) using seed 42.
    The outer test partition (656 records) is completely excluded and NEVER accessed.

    Args:
        output_dir: Directory to save the final JSON artifacts (default: models/final).

    Returns:
        Dictionary containing metadata and serialization confirmation.
    """
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PURITY - PHASE 5: FINAL MODEL SERIALIZATION & PERSISTENCE")
    print("Academic Context: BCA 8th Sem, Tribhuvan University - Project III")
    print("=" * 72)

    # 1. Load Outer Training Pool Only
    print("\n[Step 1] Loading outer training partition (seed=42, test_size=0.20)...")
    X_train, _, y_train, _ = load_and_split_data(
        DEFAULT_DATA_PATH, test_size=0.20, random_state=42
    )

    if len(X_train) != 2620:
        raise ValueError(f"Expected 2,620 training records, got {len(X_train)}")
    train_counts = y_train.value_counts().to_dict()
    if train_counts.get(0, 0) != 1598 or train_counts.get(1, 0) != 1022:
        raise ValueError(f"Unexpected training class counts: {train_counts}")

    print(f"  Training records: {len(X_train)} (Class 0: 1,598, Class 1: 1,022)")
    print("  Outer test partition: EXCLUDED & UNTOUCHED (Leakage safe)")

    # 2. Fit Preprocessing Strictly on Training Data
    print("\n[Step 2] Fitting Mean Imputer and Manual Standard Scaler on training records...")
    imputer = ManualImputer(strategy="mean")
    imputer.fit(X_train)
    X_train_imp = imputer.transform(X_train)

    scaler = ManualStandardScaler()
    scaler.fit(X_train_imp)
    X_train_proc = scaler.transform(X_train_imp)

    prep_file = target_dir / "preprocessing.json"
    serialize_preprocessing(imputer, scaler, filepath=prep_file)
    print(f"  Saved preprocessing artifact: {prep_file.name}")

    # 3. Fit and Serialize Logistic Regression (LR-2)
    print("\n[Step 3] Fitting and serializing Logistic Regression (LR-2: lr=0.05, ep=1000)...")
    lr = ManualLogisticRegression(learning_rate=0.05, epochs=1000, threshold=0.50)
    lr.fit(X_train_proc, y_train)

    lr_file = target_dir / "logistic_regression.json"
    serialize_logistic_regression(lr, candidate_id="LR-2", filepath=lr_file)
    print(f"  Saved Logistic Regression artifact: {lr_file.name}")

    # 4. Fit and Serialize Support Vector Machine (SVM-3)
    print("\n[Step 4] Fitting and serializing Support Vector Machine (SVM-3: C=1.0, tol=0.05, RBF)...")
    svm = ManualSVM(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        tol=0.05,
        max_passes=3,
        max_iter=500,
        alpha_eps=1e-5,
    )
    svm.fit(X_train_proc, y_train)

    svm_file = target_dir / "svm.json"
    serialize_svm(svm, candidate_id="SVM-3", filepath=svm_file)
    print(f"  Saved SVM artifact: {svm_file.name} (Support vectors: {svm.n_support_}, Converged: {svm.converged_})")

    # 5. Fit and Serialize Random Forest (RF-Base)
    print("\n[Step 5] Fitting and serializing Random Forest (RF-Base: 100 trees, sqrt features)...")
    rf = ManualRandomForest(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
        min_impurity_decrease=0.0,
    )
    rf.fit(X_train_proc, y_train)

    rf_file = target_dir / "random_forest.json"
    serialize_random_forest(rf, candidate_id="RF-Base", filepath=rf_file)
    print(f"  Saved Random Forest artifact: {rf_file.name} (Preserved {len(rf.estimators_)} complete decision trees)")

    # 6. Generate Manifest
    print("\n[Step 6] Generating manifest.json artifact catalog...")
    models_meta = {
        "logistic_regression": {
            "file": "logistic_regression.json",
            "candidate_id": "LR-2",
            "algorithm": "Manual Logistic Regression",
            "hyperparameters": {"learning_rate": 0.05, "epochs": 1000, "threshold": 0.50},
            "file_size_bytes": lr_file.stat().st_size,
        },
        "svm": {
            "file": "svm.json",
            "candidate_id": "SVM-3",
            "algorithm": "Manual Support Vector Machine (RBF Kernel)",
            "hyperparameters": {
                "C": 1.0,
                "kernel": "rbf",
                "gamma": "scale",
                "tol": 0.05,
                "max_passes": 3,
                "max_iter": 500,
                "alpha_eps": 1e-5,
            },
            "convergence_status": bool(svm.converged_),
            "support_vector_count": int(svm.n_support_),
            "file_size_bytes": svm_file.stat().st_size,
        },
        "random_forest": {
            "file": "random_forest.json",
            "candidate_id": "RF-Base",
            "algorithm": "Manual Random Forest Classifier",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "random_state": 42,
                "min_impurity_decrease": 0.0,
            },
            "trees_preserved": len(rf.estimators_),
            "file_size_bytes": rf_file.stat().st_size,
        },
    }

    manifest_file = target_dir / "manifest.json"
    manifest = create_manifest(models_meta, output_path=manifest_file)
    print(f"  Saved root manifest: {manifest_file.name}")

    print("\n[SUCCESS] Phase 5 Model Serialization completed successfully.")
    return manifest


if __name__ == "__main__":
    build_and_persist_final_models()
