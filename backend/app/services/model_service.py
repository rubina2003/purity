"""Model service providing singleton model loading, preprocessing, and inference.

Reuses the custom serialization and deserialization functions from backend.ml.serialization.
Loads models and preprocessing parameters once into memory at application initialization.
"""

from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from backend.ml.eda import CANONICAL_FEATURES
from backend.ml.imputation import ManualImputer
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.random_forest import ManualRandomForest
from backend.ml.scaling import ManualStandardScaler
from backend.ml.serialization import (
    DEFAULT_MODELS_DIR,
    deserialize_logistic_regression,
    deserialize_preprocessing,
    deserialize_random_forest,
    deserialize_svm,
    load_manifest,
)
from backend.ml.svm import ManualSVM


class ModelServiceUnavailableError(Exception):
    """Raised when prediction or model information is requested but models are not loaded."""
    pass


class ModelService:
    """Thread-safe singleton service for loading and querying finalized ML models."""

    def __init__(self) -> None:
        self._lock: Lock = Lock()
        self._is_initialized: bool = False
        self._init_error: Optional[str] = None
        self._models_dir: Optional[Path] = None

        self._imputer: Optional[ManualImputer] = None
        self._scaler: Optional[ManualStandardScaler] = None
        self._lr_model: Optional[ManualLogisticRegression] = None
        self._svm_model: Optional[ManualSVM] = None
        self._rf_model: Optional[ManualRandomForest] = None
        self._manifest: Optional[Dict[str, Any]] = None

    @property
    def is_initialized(self) -> bool:
        """Return True if all models and preprocessing components are loaded and ready."""
        return self._is_initialized

    @property
    def init_error(self) -> Optional[str]:
        """Return initialization error message if loading failed, else None."""
        return self._init_error

    def initialize(
        self,
        models_dir: Optional[Path] = None,
        force_reload: bool = False,
        raise_on_error: bool = False,
    ) -> bool:
        """Load manifest, preprocessing, and all three models from disk into memory.

        Ensures models are loaded once. Subsequent calls return immediately unless
        force_reload is True.

        Args:
            models_dir: Directory containing models/final/ JSON artifacts.
            force_reload: If True, bypasses singleton check and reloads from disk.
            raise_on_error: If True, re-raises any exception during initialization.

        Returns:
            True if initialization succeeded, False otherwise.
        """
        with self._lock:
            if self._is_initialized and not force_reload:
                return True

            target_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
            self._models_dir = target_dir

            try:
                # 1. Load and validate manifest
                manifest_path = target_dir / "manifest.json"
                if not manifest_path.exists():
                    raise FileNotFoundError(f"Manifest not found at {manifest_path.name}")
                manifest = load_manifest(target_dir)

                # Verify version
                if manifest.get("manifest_version") != "1.0.0":
                    raise ValueError(
                        f"Unsupported manifest version: {manifest.get('manifest_version')}"
                    )

                # Verify canonical features
                dataset_meta = manifest.get("dataset", {})
                canonical_features = dataset_meta.get("canonical_features", [])
                if canonical_features != list(CANONICAL_FEATURES):
                    raise ValueError("Manifest canonical features do not match project schema.")

                # 2. Load Preprocessing (Mean Imputer + Standard Scaler)
                prep_path = target_dir / "preprocessing.json"
                if not prep_path.exists():
                    raise FileNotFoundError(f"Preprocessing artifact not found at {prep_path.name}")
                imputer, scaler = deserialize_preprocessing(prep_path)

                # 3. Load Logistic Regression (LR-2)
                lr_path = target_dir / "logistic_regression.json"
                if not lr_path.exists():
                    raise FileNotFoundError(f"Logistic regression artifact not found at {lr_path.name}")
                lr_model = deserialize_logistic_regression(lr_path)

                # 4. Load Support Vector Machine (SVM-3)
                svm_path = target_dir / "svm.json"
                if not svm_path.exists():
                    raise FileNotFoundError(f"SVM artifact not found at {svm_path.name}")
                svm_model = deserialize_svm(svm_path)

                # 5. Load Random Forest (RF-Base)
                rf_path = target_dir / "random_forest.json"
                if not rf_path.exists():
                    raise FileNotFoundError(f"Random forest artifact not found at {rf_path.name}")
                rf_model = deserialize_random_forest(rf_path)

                # Verify fitted states and feature compatibility
                for name, comp in [
                    ("imputer", imputer),
                    ("scaler", scaler),
                    ("logistic_regression", lr_model),
                    ("svm", svm_model),
                    ("random_forest", rf_model),
                ]:
                    if comp.feature_names_in_ != list(CANONICAL_FEATURES):
                        raise ValueError(f"Feature schema mismatch in {name}.")

                # Assign loaded components
                self._manifest = manifest
                self._imputer = imputer
                self._scaler = scaler
                self._lr_model = lr_model
                self._svm_model = svm_model
                self._rf_model = rf_model

                self._is_initialized = True
                self._init_error = None
                return True

            except Exception as exc:
                self._is_initialized = False
                self._init_error = str(exc)
                self._imputer = None
                self._scaler = None
                self._lr_model = None
                self._svm_model = None
                self._rf_model = None
                self._manifest = None

                if raise_on_error:
                    raise
                return False

    def predict(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Execute end-to-end inference across all three finalized models.

        Args:
            X: Single-row DataFrame containing the 9 canonical features.

        Returns:
            Dictionary containing individual predictions and outputs for each model.

        Raises:
            ModelServiceUnavailableError: If models are not loaded.
        """
        if not self._is_initialized:
            raise ModelServiceUnavailableError(
                "Model service is not initialized or unavailable."
            )

        # 1. Apply frozen training Mean Imputation
        X_imp = self._imputer.transform(X)

        # 2. Apply frozen training Standard Scaling
        X_proc = self._scaler.transform(X_imp)

        # 3. Logistic Regression Inference (Baseline)
        # Continuous output: uncalibrated estimated sigmoid probability of class 1
        lr_class = int(self._lr_model.predict(X_proc)[0])
        lr_prob_1 = float(self._lr_model.predict_proba(X_proc)[0, 1])
        lr_label = "Potable" if lr_class == 1 else "Non-potable"
        lr_thr = float(self._lr_model.threshold)

        # 4. Support Vector Machine Inference (Primary Model)
        # Continuous output: raw decision margin f(x) (NOT a probability);
        # applied decision rule: f(x) >= threshold (-0.280) -> 1 else 0
        svm_score = float(self._svm_model.decision_function(X_proc)[0])
        svm_class = int(self._svm_model.predict(X_proc)[0])
        svm_label = "Potable" if svm_class == 1 else "Non-potable"
        svm_thr = float(self._svm_model.threshold)

        # 5. Random Forest Inference (Secondary Model)
        # Deployed prediction uses soft-leaf scoring at threshold 0.470.
        # Hard-vote proportion is computed separately from the exact same fitted trees
        # for comparison and legacy prediction_history.rf_vote_proportion compatibility.
        rf_class = int(self._rf_model.predict(X_proc)[0])
        rf_soft_1 = float(self._rf_model.predict_soft_leaf_proba(X_proc)[0, 1])
        rf_hard_1 = float(self._rf_model.predict_hard_vote_proba(X_proc)[0, 1])
        rf_label = "Potable" if rf_class == 1 else "Non-potable"
        rf_thr = float(self._rf_model.threshold)
        rf_mode = str(self._rf_model.scoring_mode)

        models_meta = self._manifest.get("models", {}) if self._manifest else {}

        return {
            "logistic_regression": {
                "model_name": "Logistic Regression",
                "candidate_id": models_meta.get("logistic_regression", {}).get("candidate_id", "LR-2-Stage6"),
                "role": "baseline",
                "predicted_class": lr_class,
                "predicted_label": lr_label,
                "score": round(lr_prob_1, 5),
                "estimated_probability_class_1": round(lr_prob_1, 5),
                "threshold": lr_thr,
                "score_type": "estimated_sigmoid_probability",
                "calibration_status": "uncalibrated",
            },
            "svm": {
                "model_name": "Support Vector Machine",
                "candidate_id": models_meta.get("svm", {}).get("candidate_id", "SVM-3-Stage6"),
                "role": "primary",
                "predicted_class": svm_class,
                "predicted_label": svm_label,
                "score": round(svm_score, 5),
                "decision_score": round(svm_score, 5),
                "raw_decision_margin": round(svm_score, 5),
                "threshold": svm_thr,
                "score_type": "raw_decision_margin",
            },
            "random_forest": {
                "model_name": "Random Forest",
                "candidate_id": models_meta.get("random_forest", {}).get("candidate_id", "RF-Reg-SoftLeaf-Stage6"),
                "role": "secondary",
                "predicted_class": rf_class,
                "predicted_label": rf_label,
                "score": round(rf_soft_1, 5),
                "soft_leaf_score": round(rf_soft_1, 5),
                "hard_vote_proportion": round(rf_hard_1, 5),
                # Legacy compatibility key: ALWAYS holds the true hard-vote proportion,
                # never the soft-leaf score, preserving prediction_history.rf_vote_proportion.
                "class_1_vote_proportion": round(rf_hard_1, 5),
                "threshold": rf_thr,
                "scoring_mode": rf_mode,
                "score_type": "uncalibrated_soft_leaf_proportion",
                "calibration_status": "uncalibrated",
            },
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Return non-sensitive model metadata and configuration details.

        Returns:
            Dictionary containing model configuration, manifest version, and feature specs.

        Raises:
            ModelServiceUnavailableError: If models are not loaded.
        """
        if not self._is_initialized or self._manifest is None:
            raise ModelServiceUnavailableError(
                "Model service is not initialized or unavailable."
            )

        models_meta = self._manifest.get("models", {})
        prep_meta = self._manifest.get("preprocessing_artifact", {})
        lr_meta = models_meta.get("logistic_regression", {})
        svm_meta = models_meta.get("svm", {})
        rf_meta = models_meta.get("random_forest", {})

        lr_thr = float(self._lr_model.threshold)
        svm_thr = float(self._svm_model.threshold)
        rf_thr = float(self._rf_model.threshold)
        rf_mode = str(self._rf_model.scoring_mode)

        return {
            "manifest_version": self._manifest.get("manifest_version", "1.0.0"),
            "model_release_version": self._manifest.get("model_release_version", "2.0.0-stage6"),
            "project_name": self._manifest.get("project_name", "Purity"),
            "academic_context": self._manifest.get("academic_context", ""),
            "canonical_features": list(CANONICAL_FEATURES),
            "feature_count": len(CANONICAL_FEATURES),
            "disclaimer": (
                "Model scores are uncalibrated statistical decision-support outputs derived from a "
                "public benchmark dataset. They do not represent calibrated probabilities of safe "
                "drinking water and do not replace laboratory water-quality testing."
            ),
            "preprocessing": {
                "pipeline": prep_meta.get("pipeline", "Mean Imputation + Manual Standard Scaling"),
                "training_records_used": prep_meta.get("training_records_used", 2620),
            },
            "threshold_selection": self._manifest.get("threshold_selection", {}),
            "models": {
                "logistic_regression": {
                    "model_name": "Logistic Regression",
                    "candidate_id": lr_meta.get("candidate_id", "LR-2-Stage6"),
                    "role": lr_meta.get("role", "baseline"),
                    "algorithm": "Manual Logistic Regression",
                    "output_type": "estimated_probability_class_1",
                    "score_type": "estimated_sigmoid_probability",
                    "calibration_status": "uncalibrated",
                    "decision_threshold": lr_thr,
                    "decision_rule": f"estimated_sigmoid_probability >= {lr_thr:.3f} -> class 1, else class 0",
                    "hyperparameters": {
                        "learning_rate": float(self._lr_model.learning_rate),
                        "epochs": int(self._lr_model.epochs),
                        "threshold": lr_thr,
                        "regularization": None,
                    },
                    "stage6_outer_test_metrics": lr_meta.get("stage6_outer_test_metrics", {}),
                },
                "svm": {
                    "model_name": "Support Vector Machine",
                    "candidate_id": svm_meta.get("candidate_id", "SVM-3-Stage6"),
                    "role": svm_meta.get("role", "primary"),
                    "algorithm": "Manual Support Vector Machine (RBF Kernel)",
                    "output_type": "raw_decision_margin",
                    "score_type": "raw_decision_margin",
                    "calibration_status": "not_applicable_raw_margin",
                    "decision_threshold": svm_thr,
                    "decision_rule": f"raw_decision_margin >= {svm_thr:.3f} -> class 1, else class 0",
                    "support_vector_count": int(self._svm_model.n_support_),
                    "convergence_status": bool(self._svm_model.converged_),
                    "hyperparameters": {
                        "C": float(self._svm_model.C),
                        "kernel": str(self._svm_model.kernel),
                        "gamma": self._svm_model.gamma,
                        "gamma_resolved": float(self._svm_model.gamma_),
                        "tol": float(self._svm_model.tol),
                        "max_passes": int(self._svm_model.max_passes),
                        "max_iter": int(self._svm_model.max_iter),
                        "alpha_eps": float(self._svm_model.alpha_eps),
                        "threshold": svm_thr,
                    },
                    "stage6_outer_test_metrics": svm_meta.get("stage6_outer_test_metrics", {}),
                },
                "random_forest": {
                    "model_name": "Random Forest",
                    "candidate_id": rf_meta.get("candidate_id", "RF-Reg-SoftLeaf-Stage6"),
                    "role": rf_meta.get("role", "secondary"),
                    "algorithm": "Manual Random Forest Classifier",
                    "output_type": "uncalibrated_soft_leaf_proportion",
                    "score_type": "uncalibrated_soft_leaf_proportion",
                    "scoring_mode": rf_mode,
                    "calibration_status": "uncalibrated",
                    "hard_vote_comparison_available": True,
                    "decision_threshold": rf_thr,
                    "decision_rule": f"soft_leaf_score >= {rf_thr:.3f} -> class 1, else class 0",
                    "n_estimators": int(self._rf_model.n_estimators_),
                    "total_nodes": int(sum(t.n_nodes_ for t in self._rf_model.estimators_)),
                    "hyperparameters": {
                        "n_estimators": int(self._rf_model.n_estimators),
                        "max_depth": self._rf_model.max_depth,
                        "min_samples_split": int(self._rf_model.min_samples_split),
                        "min_samples_leaf": int(self._rf_model.min_samples_leaf),
                        "max_features": self._rf_model.max_features,
                        "random_state": self._rf_model.random_state,
                        "min_impurity_decrease": float(self._rf_model.min_impurity_decrease),
                        "scoring_mode": rf_mode,
                        "threshold": rf_thr,
                    },
                    "stage6_outer_test_metrics": rf_meta.get("stage6_outer_test_metrics", {}),
                },
            },
        }


# Global singleton instance
model_service = ModelService()
