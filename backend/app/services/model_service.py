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

        # 3. Logistic Regression Inference
        # Continuous output: estimated sigmoid probability of class 1
        lr_class = int(self._lr_model.predict(X_proc)[0])
        lr_prob_1 = float(self._lr_model.predict_proba(X_proc)[0, 1])
        lr_label = "Potable" if lr_class == 1 else "Non-potable"

        # 4. Support Vector Machine Inference
        # Continuous output: raw decision score (margin) f(x); score >= 0 -> 1, score < 0 -> 0
        svm_score = float(self._svm_model.decision_function(X_proc)[0])
        svm_class = int(self._svm_model.predict(X_proc)[0])
        svm_label = "Potable" if svm_class == 1 else "Non-potable"

        # 5. Random Forest Inference
        # Continuous output: uncalibrated positive vote proportion
        rf_class = int(self._rf_model.predict(X_proc)[0])
        rf_vote_1 = float(self._rf_model.predict_proba(X_proc)[0, 1])
        rf_label = "Potable" if rf_class == 1 else "Non-potable"

        return {
            "logistic_regression": {
                "model_name": "Logistic Regression",
                "predicted_class": lr_class,
                "predicted_label": lr_label,
                "estimated_probability_class_1": round(lr_prob_1, 5),
            },
            "svm": {
                "model_name": "Support Vector Machine",
                "predicted_class": svm_class,
                "predicted_label": svm_label,
                "decision_score": round(svm_score, 5),
            },
            "random_forest": {
                "model_name": "Random Forest",
                "predicted_class": rf_class,
                "predicted_label": rf_label,
                "class_1_vote_proportion": round(rf_vote_1, 5),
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

        return {
            "manifest_version": self._manifest.get("manifest_version", "1.0.0"),
            "project_name": self._manifest.get("project_name", "Purity"),
            "academic_context": self._manifest.get("academic_context", ""),
            "canonical_features": list(CANONICAL_FEATURES),
            "feature_count": len(CANONICAL_FEATURES),
            "preprocessing": {
                "pipeline": prep_meta.get("pipeline", "Mean Imputation + Manual Standard Scaling"),
                "training_records_used": prep_meta.get("training_records_used", 2620),
            },
            "models": {
                "logistic_regression": {
                    "model_name": "Logistic Regression",
                    "candidate_id": models_meta.get("logistic_regression", {}).get("candidate_id", "LR-2"),
                    "algorithm": "Manual Logistic Regression",
                    "output_type": "estimated_probability_class_1",
                    "decision_threshold": 0.50,
                    "hyperparameters": {
                        "learning_rate": 0.05,
                        "epochs": 1000,
                        "threshold": 0.50,
                    },
                },
                "svm": {
                    "model_name": "Support Vector Machine",
                    "candidate_id": models_meta.get("svm", {}).get("candidate_id", "SVM-3"),
                    "algorithm": "Manual Support Vector Machine (RBF Kernel)",
                    "output_type": "decision_score",
                    "decision_rule": "score >= 0 -> class 1, score < 0 -> class 0",
                    "hyperparameters": {
                        "C": 1.0,
                        "kernel": "rbf",
                        "gamma": "scale",
                        "tol": 0.05,
                    },
                },
                "random_forest": {
                    "model_name": "Random Forest",
                    "candidate_id": models_meta.get("random_forest", {}).get("candidate_id", "RF-Base"),
                    "algorithm": "Manual Random Forest Classifier",
                    "output_type": "class_1_vote_proportion",
                    "n_estimators": 100,
                    "hyperparameters": {
                        "n_estimators": 100,
                        "max_depth": None,
                        "max_features": "sqrt",
                        "random_state": 42,
                    },
                },
            },
        }


# Global singleton instance
model_service = ModelService()
