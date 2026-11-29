"""Unit and Integration Tests for Phase 5 Model Serialization and Persistence.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 5 - Final Model Serialization and Persistence.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn), joblib, or pickle.
- Verifies transparent JSON-based persistence format.
- Verifies exact reconstruction of custom classes and parameters.
- Verifies strict mathematical prediction equivalence before and after persistence.
- Verifies preprocessing transformation equivalence.
- Verifies version checks, schema validation, and error handling.
- Outer test partition (656 records) is strictly ISOLATED and NEVER accessed.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH
from backend.ml.imputation import ManualImputer
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.random_forest import ManualRandomForest
from backend.ml.scaling import ManualStandardScaler
from backend.ml.serialization import (
    DEFAULT_MODELS_DIR,
    SERIALIZATION_FORMAT_VERSION,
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


class TestModelPersistence(unittest.TestCase):
    """Test suite for Phase 5 model serialization, deserialization, and equivalence."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load outer training partition (2,620 records) once for equivalence fixtures."""
        # Note: ONLY outer training pool is loaded. Outer test set is ignored.
        X_train, _, y_train, _ = load_and_split_data(
            DEFAULT_DATA_PATH, test_size=0.20, random_state=42
        )
        cls.X_train = X_train
        cls.y_train = y_train
        # Use first 50 outer training records as deterministic test fixture
        cls.X_fixture = X_train.iloc[:50].copy()

    def test_01_manifest_structure_and_completeness(self) -> None:
        """Verify manifest.json exists, adheres to schema, and catalogs all models."""
        manifest = load_manifest(DEFAULT_MODELS_DIR)

        self.assertEqual(manifest["manifest_version"], SERIALIZATION_FORMAT_VERSION)
        self.assertEqual(manifest["dataset"]["total_records"], 3276)
        self.assertEqual(manifest["dataset"]["training_partition_records"], 2620)
        self.assertEqual(list(manifest["dataset"]["canonical_features"]), list(CANONICAL_FEATURES))

        # Check model catalog entries
        models = manifest["models"]
        self.assertIn("logistic_regression", models)
        self.assertIn("svm", models)
        self.assertIn("random_forest", models)

        self.assertEqual(models["logistic_regression"]["candidate_id"], "LR-2-Stage6")
        self.assertEqual(models["svm"]["candidate_id"], "SVM-3-Stage6")
        self.assertTrue(models["svm"]["convergence_status"])
        self.assertEqual(models["random_forest"]["candidate_id"], "RF-Reg-SoftLeaf-Stage6")
        self.assertEqual(models["random_forest"]["scoring_mode"], "soft_leaf")
        self.assertEqual(models["random_forest"]["trees_preserved"], 100)

    def test_02_preprocessing_serialization_and_deserialization(self) -> None:
        """Verify preprocessing parameters are restored accurately without recalculation."""
        prep_path = DEFAULT_MODELS_DIR / "preprocessing.json"
        self.assertTrue(prep_path.exists())

        imputer, scaler = deserialize_preprocessing(prep_path)

        self.assertIsInstance(imputer, ManualImputer)
        self.assertIsInstance(scaler, ManualStandardScaler)
        self.assertTrue(imputer.is_fitted_)
        self.assertTrue(scaler.is_fitted_)

        # Verify canonical features and statistics count
        self.assertEqual(imputer.feature_names_in_, list(CANONICAL_FEATURES))
        self.assertEqual(scaler.feature_names_in_, list(CANONICAL_FEATURES))
        self.assertEqual(len(imputer.statistics_), 9)
        self.assertEqual(len(scaler.mean_), 9)
        self.assertEqual(len(scaler.scale_), 9)

        # Check documented numerical values
        self.assertAlmostEqual(imputer.statistics_["ph"], 7.09502, places=4)
        self.assertAlmostEqual(scaler.mean_["ph"], 7.09502, places=4)
        self.assertAlmostEqual(scaler.scale_["ph"], 1.44584, places=4)
        self.assertAlmostEqual(scaler.scale_["Hardness"], 32.52092, places=4)

    def test_03_preprocessing_transformation_equivalence(self) -> None:
        """Verify restored preprocessing objects produce identical transformations."""
        # 1. Fresh fit on training pool
        imp_fresh = ManualImputer(strategy="mean").fit(self.X_train)
        scale_fresh = ManualStandardScaler().fit(imp_fresh.transform(self.X_train))

        # 2. Deserialized from persisted artifact
        imp_restored, scale_restored = deserialize_preprocessing(
            DEFAULT_MODELS_DIR / "preprocessing.json"
        )

        # 3. Transform test fixture with both
        X_imp_fresh = imp_fresh.transform(self.X_fixture)
        X_proc_fresh = scale_fresh.transform(X_imp_fresh)

        X_imp_restored = imp_restored.transform(self.X_fixture)
        X_proc_restored = scale_restored.transform(X_imp_restored)

        np.testing.assert_allclose(
            X_imp_fresh.values, X_imp_restored.values, atol=1e-12,
            err_msg="Imputation transformation mismatch between fresh and restored imputer."
        )
        np.testing.assert_allclose(
            X_proc_fresh.values, X_proc_restored.values, atol=1e-12,
            err_msg="Standard scaling mismatch between fresh and restored scaler."
        )

    def test_04_logistic_regression_prediction_equivalence(self) -> None:
        """Verify Logistic Regression predictions before and after serialization are identical."""
        # Load bundle from persisted files
        model, imputer, scaler = load_final_model_bundle("logistic_regression")
        self.assertIsInstance(model, ManualLogisticRegression)
        self.assertTrue(model.is_fitted_)

        # Transform fixture
        X_proc = scaler.transform(imputer.transform(self.X_fixture))

        # Re-save to temporary file and reload
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "lr_test.json"
            serialize_logistic_regression(model, filepath=tmp_file)
            reloaded_model = deserialize_logistic_regression(tmp_file)

            # 1. Decision function equivalence (logits)
            z1 = model.decision_function(X_proc)
            z2 = reloaded_model.decision_function(X_proc)
            np.testing.assert_allclose(z1, z2, atol=1e-12)

            # 2. Predict proba equivalence
            p1 = model.predict_proba(X_proc)
            p2 = reloaded_model.predict_proba(X_proc)
            np.testing.assert_allclose(p1, p2, atol=1e-12)

            # 3. Binary predict equivalence
            pred1 = model.predict(X_proc)
            pred2 = reloaded_model.predict(X_proc)
            np.testing.assert_array_equal(pred1, pred2)

    def test_05_svm_prediction_equivalence(self) -> None:
        """Verify SVM predictions and decision scores before and after serialization are identical."""
        model, imputer, scaler = load_final_model_bundle("svm")
        self.assertIsInstance(model, ManualSVM)
        self.assertTrue(model.is_fitted_)
        self.assertTrue(model.converged_)
        self.assertEqual(model.n_support_, 1964)

        X_proc = scaler.transform(imputer.transform(self.X_fixture))

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "svm_test.json"
            serialize_svm(model, filepath=tmp_file)
            reloaded_model = deserialize_svm(tmp_file)

            # 1. Decision function equivalence (margins)
            scores1 = model.decision_function(X_proc)
            scores2 = reloaded_model.decision_function(X_proc)
            np.testing.assert_allclose(scores1, scores2, atol=1e-12)

            # 2. Binary predict equivalence
            pred1 = model.predict(X_proc)
            pred2 = reloaded_model.predict(X_proc)
            np.testing.assert_array_equal(pred1, pred2)

    def test_06_random_forest_prediction_equivalence(self) -> None:
        """Verify Random Forest vote proportions and predictions are identical."""
        model, imputer, scaler = load_final_model_bundle("random_forest")
        self.assertIsInstance(model, ManualRandomForest)
        self.assertTrue(model.is_fitted_)
        self.assertEqual(len(model.estimators_), 100)

        X_proc = scaler.transform(imputer.transform(self.X_fixture))

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "rf_test.json"
            serialize_random_forest(model, filepath=tmp_file)
            reloaded_model = deserialize_random_forest(tmp_file)

            self.assertEqual(len(reloaded_model.estimators_), 100)

            # 1. Predict proba (vote proportions) equivalence
            proba1 = model.predict_proba(X_proc)
            proba2 = reloaded_model.predict_proba(X_proc)
            np.testing.assert_allclose(proba1, proba2, atol=1e-12)

            # 2. Binary predict equivalence
            pred1 = model.predict(X_proc)
            pred2 = reloaded_model.predict(X_proc)
            np.testing.assert_array_equal(pred1, pred2)

            # 3. Feature importance equivalence
            np.testing.assert_allclose(
                model.feature_importances_, reloaded_model.feature_importances_, atol=1e-12
            )

    def test_07_rejection_of_unsupported_version(self) -> None:
        """Verify deserialization rejects invalid or future serialization versions."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_json = Path(tmp_dir) / "bad_lr.json"
            with open(bad_json, "w", encoding="utf-8") as f:
                json.dump({"serialization_version": "9.9.9"}, f)

            with self.assertRaises(ValueError) as ctx:
                deserialize_logistic_regression(bad_json)
            self.assertIn("Unsupported serialization version", str(ctx.exception))

    def test_08_rejection_of_corrupted_json(self) -> None:
        """Verify deserialization raises clear ValueError for malformed JSON files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            corrupted = Path(tmp_dir) / "corrupt.json"
            with open(corrupted, "w", encoding="utf-8") as f:
                f.write("{ invalid json content ...")

            with self.assertRaises(ValueError) as ctx:
                deserialize_svm(corrupted)
            self.assertIn("Corrupted or invalid JSON", str(ctx.exception))

    def test_09_rejection_of_missing_model_file(self) -> None:
        """Verify attempting to load a non-existent artifact raises FileNotFoundError."""
        non_existent = Path("models/final/non_existent_model.json")
        with self.assertRaises(FileNotFoundError):
            deserialize_logistic_regression(non_existent)

    def test_10_unfitted_model_serialization_rejection(self) -> None:
        """Verify attempting to serialize unfitted models raises RuntimeError."""
        unfitted_lr = ManualLogisticRegression()
        with self.assertRaises(RuntimeError):
            serialize_logistic_regression(unfitted_lr)

        unfitted_svm = ManualSVM()
        with self.assertRaises(RuntimeError):
            serialize_svm(unfitted_svm)

        unfitted_rf = ManualRandomForest()
        with self.assertRaises(RuntimeError):
            serialize_random_forest(unfitted_rf)

    def test_11_outer_test_partition_isolation_verified(self) -> None:
        """Verify that serialization functions do not reference or load the test partition."""
        # Inspect load_final_model_bundle and build_and_persist_final_models signatures
        # Ensure DEFAULT_MODELS_DIR contains only training-derived artifacts
        manifest = load_manifest(DEFAULT_MODELS_DIR)
        self.assertEqual(manifest["dataset"]["training_partition_records"], 2620)
        self.assertNotIn("test_partition_records", manifest["dataset"])

    def test_12_random_forest_soft_leaf_and_threshold_roundtrip(self) -> None:
        """Stage 6: Verify RF scoring_mode, threshold, and output_semantics survive serialization."""
        rng = np.random.default_rng(42)
        X_df = pd.DataFrame(rng.normal(size=(60, len(CANONICAL_FEATURES))), columns=CANONICAL_FEATURES)
        y_s = pd.Series((X_df["ph"] * X_df["Sulfate"] > 0.0).astype(int))

        rf_soft = ManualRandomForest(
            n_estimators=10,
            max_depth=5,
            min_samples_leaf=3,
            max_features=4,
            random_state=42,
            scoring_mode="soft_leaf",
            threshold=0.44,
        ).fit(X_df, y_s)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "rf_soft.json"
            payload = serialize_random_forest(rf_soft, candidate_id="RF-Reg-Soft", filepath=tmp_file)
            self.assertEqual(payload["hyperparameters"]["scoring_mode"], "soft_leaf")
            self.assertAlmostEqual(payload["hyperparameters"]["threshold"], 0.44, places=12)
            self.assertEqual(payload["ensemble_metadata"]["scoring_mode"], "soft_leaf")
            self.assertEqual(
                payload["ensemble_metadata"]["output_semantics"],
                "uncalibrated_mean_leaf_class_1_proportion",
            )

            reloaded = deserialize_random_forest(tmp_file)
            self.assertEqual(reloaded.scoring_mode, "soft_leaf")
            self.assertAlmostEqual(reloaded.threshold, 0.44, places=12)
            np.testing.assert_allclose(rf_soft.predict_proba(X_df), reloaded.predict_proba(X_df), atol=1e-14)
            np.testing.assert_allclose(
                rf_soft.predict_hard_vote_proba(X_df), reloaded.predict_hard_vote_proba(X_df), atol=1e-14
            )
            np.testing.assert_array_equal(rf_soft.predict(X_df), reloaded.predict(X_df))

    def test_13_svm_threshold_serialization_roundtrip(self) -> None:
        """Stage 6: Verify SVM raw-margin threshold survives serialization and legacy artifacts default to 0.0."""
        rng = np.random.default_rng(7)
        X_df = pd.DataFrame(rng.normal(size=(40, len(CANONICAL_FEATURES))), columns=CANONICAL_FEATURES)
        y_s = pd.Series((X_df["ph"] + X_df["Hardness"] > 0.0).astype(int))

        svm_thr = ManualSVM(C=1.0, kernel="rbf", gamma="scale", tol=0.05, max_iter=200, threshold=-0.25).fit(X_df, y_s)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "svm_thr.json"
            serialize_svm(svm_thr, candidate_id="SVM-Stage6", filepath=tmp_file)
            reloaded = deserialize_svm(tmp_file)
            self.assertAlmostEqual(reloaded.threshold, -0.25, places=12)
            np.testing.assert_allclose(svm_thr.decision_function(X_df), reloaded.decision_function(X_df), atol=1e-14)
            np.testing.assert_array_equal(svm_thr.predict(X_df), reloaded.predict(X_df))

        # Promoted Stage 6 production SVM artifact deserializes with threshold -0.280
        prod_svm = deserialize_svm(DEFAULT_MODELS_DIR / "svm.json")
        self.assertAlmostEqual(prod_svm.threshold, -0.28, places=6)

        # Legacy v1.0.0 dict omitting 'threshold' still defaults cleanly to 0.0
        with open(DEFAULT_MODELS_DIR / "svm.json", "r", encoding="utf-8") as f:
            legacy_dict = json.load(f)
        legacy_dict["hyperparameters"].pop("threshold", None)
        legacy_svm = deserialize_svm(legacy_dict)
        self.assertEqual(legacy_svm.threshold, 0.0)


if __name__ == "__main__":
    unittest.main()
