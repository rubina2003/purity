"""Comprehensive automated tests for Purity Flask API (Phase 6.1).

Covers:
1. Application and initialization (Flask factory, singleton loading, health check).
2. Prediction endpoint (complete features, missing features, continuous outputs, SVM decision rule).
3. Input validation contract (missing body, invalid JSON, missing/extra/misspelled keys, booleans, non-numerics).
4. Model info endpoint (sanitized metadata, no leaked internals).
5. Error handling (405, 503, consistent JSON error schema).
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.app import create_app
from backend.app.services.model_service import ModelService, model_service
from backend.ml.eda import CANONICAL_FEATURES


class TestPurityAPI(unittest.TestCase):
    """Test suite for Flask REST API endpoints and model inference."""

    @classmethod
    def setUpClass(cls):
        """Set up test Flask client with initialized models."""
        cls.app = create_app("testing", init_models=True)
        cls.client = cls.app.test_client()

        # Canonical sample feature payload (Kathmandu Treated Spring water profile)
        cls.valid_payload = {
            "features": {
                "ph": 7.2,
                "Hardness": 180.0,
                "Solids": 18500.0,
                "Chloramines": 6.8,
                "Sulfate": 310.0,
                "Conductivity": 420.0,
                "Organic_carbon": 12.5,
                "Trihalomethanes": 62.0,
                "Turbidity": 3.2,
            }
        }

    # =========================================================================
    # 1. Application and Initialization Tests
    # =========================================================================

    def test_01_app_initialization_and_testing_config(self):
        """Verify Flask app initializes with testing configuration."""
        self.assertTrue(self.app.config["TESTING"])
        self.assertTrue(hasattr(self.app, "model_service"))
        self.assertTrue(self.app.model_service.is_initialized)

    def test_02_health_endpoint_healthy(self):
        """Verify GET /api/health reports healthy readiness when models are loaded."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["backend"], "operational")
        self.assertTrue(data["model_service"]["initialized"])
        self.assertTrue(data["model_service"]["models_loaded"]["logistic_regression"])
        self.assertTrue(data["model_service"]["models_loaded"]["svm"])
        self.assertTrue(data["model_service"]["models_loaded"]["random_forest"])

    def test_03_model_loading_is_singleton(self):
        """Verify model service does not reload 59MB tree graphs on repeated calls."""
        rf_id_before = id(model_service._rf_model)
        # Calling initialize again without force_reload should be a no-op
        res = model_service.initialize()
        self.assertTrue(res)
        rf_id_after = id(model_service._rf_model)
        self.assertEqual(rf_id_before, rf_id_after)

    def test_04_missing_artifacts_handling(self):
        """Verify uninitialized model service safely returns 503 without crashing."""
        dummy_service = ModelService()
        with tempfile.TemporaryDirectory() as tmp_dir:
            res = dummy_service.initialize(models_dir=Path(tmp_dir), raise_on_error=False)
            self.assertFalse(res)
            self.assertFalse(dummy_service.is_initialized)
            self.assertIsNotNone(dummy_service.init_error)

    # =========================================================================
    # 2. Prediction Endpoint Tests
    # =========================================================================

    def test_05_prediction_success_complete_features(self):
        """Verify POST /api/predict returns predictions from all three models."""
        response = self.client.post(
            "/api/predict",
            data=json.dumps(self.valid_payload),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("results", data)
        results = data["results"]

        # 1. Logistic Regression outputs
        self.assertIn("logistic_regression", results)
        lr_res = results["logistic_regression"]
        self.assertEqual(lr_res["model_name"], "Logistic Regression")
        self.assertIn(lr_res["predicted_class"], (0, 1))
        self.assertIn(lr_res["predicted_label"], ("Non-potable", "Potable"))
        self.assertIn("estimated_probability_class_1", lr_res)
        self.assertGreaterEqual(lr_res["estimated_probability_class_1"], 0.0)
        self.assertLessEqual(lr_res["estimated_probability_class_1"], 1.0)
        self.assertAlmostEqual(lr_res["threshold"], 0.50, places=6)
        self.assertEqual(lr_res["score_type"], "estimated_sigmoid_probability")
        self.assertEqual(lr_res["calibration_status"], "uncalibrated")

        # 2. SVM outputs
        self.assertIn("svm", results)
        svm_res = results["svm"]
        self.assertEqual(svm_res["model_name"], "Support Vector Machine")
        self.assertIn(svm_res["predicted_class"], (0, 1))
        self.assertIn(svm_res["predicted_label"], ("Non-potable", "Potable"))
        self.assertIn("decision_score", svm_res)
        self.assertIsInstance(svm_res["decision_score"], (int, float))
        self.assertAlmostEqual(svm_res["threshold"], -0.28, places=6)
        self.assertEqual(svm_res["score_type"], "raw_decision_margin")
        self.assertEqual(svm_res["raw_decision_margin"], svm_res["decision_score"])

        # Verify SVM raw decision-margin rule: score >= threshold (-0.28) -> 1, else 0
        if svm_res["decision_score"] >= svm_res["threshold"]:
            self.assertEqual(svm_res["predicted_class"], 1)
            self.assertEqual(svm_res["predicted_label"], "Potable")
        else:
            self.assertEqual(svm_res["predicted_class"], 0)
            self.assertEqual(svm_res["predicted_label"], "Non-potable")

        # 3. Random Forest outputs
        self.assertIn("random_forest", results)
        rf_res = results["random_forest"]
        self.assertEqual(rf_res["model_name"], "Random Forest")
        self.assertIn(rf_res["predicted_class"], (0, 1))
        self.assertIn(rf_res["predicted_label"], ("Non-potable", "Potable"))
        self.assertIn("soft_leaf_score", rf_res)
        self.assertIn("hard_vote_proportion", rf_res)
        self.assertIn("class_1_vote_proportion", rf_res)
        self.assertGreaterEqual(rf_res["soft_leaf_score"], 0.0)
        self.assertLessEqual(rf_res["soft_leaf_score"], 1.0)
        self.assertGreaterEqual(rf_res["hard_vote_proportion"], 0.0)
        self.assertLessEqual(rf_res["hard_vote_proportion"], 1.0)
        # Legacy DB compatibility key must always equal hard_vote_proportion, never soft_leaf_score
        self.assertEqual(rf_res["class_1_vote_proportion"], rf_res["hard_vote_proportion"])
        self.assertEqual(rf_res["scoring_mode"], "soft_leaf")
        self.assertEqual(rf_res["score_type"], "uncalibrated_soft_leaf_proportion")
        self.assertEqual(rf_res["calibration_status"], "uncalibrated")
        self.assertAlmostEqual(rf_res["threshold"], 0.47, places=6)
        expected_rf_class = 1 if rf_res["soft_leaf_score"] >= rf_res["threshold"] else 0
        self.assertEqual(rf_res["predicted_class"], expected_rf_class)

    def test_06_prediction_with_missing_values_imputed(self):
        """Verify null and empty string measurements use frozen training mean imputation."""
        payload_with_missing = {
            "features": {
                "ph": None,  # Missing pH
                "Hardness": 180.0,
                "Solids": 18500.0,
                "Chloramines": "",  # Missing Chloramines as empty string
                "Sulfate": None,  # Missing Sulfate
                "Conductivity": 420.0,
                "Organic_carbon": 12.5,
                "Trihalomethanes": None,  # Missing Trihalomethanes
                "Turbidity": 3.2,
            }
        }
        response = self.client.post(
            "/api/predict",
            data=json.dumps(payload_with_missing),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("results", data)
        self.assertIn("logistic_regression", data["results"])
        self.assertIn("svm", data["results"])
        self.assertIn("random_forest", data["results"])

    def test_07_prediction_determinism(self):
        """Verify identical input payloads produce strictly identical predictions."""
        res1 = self.client.post(
            "/api/predict",
            data=json.dumps(self.valid_payload),
            content_type="application/json",
        ).get_json()

        res2 = self.client.post(
            "/api/predict",
            data=json.dumps(self.valid_payload),
            content_type="application/json",
        ).get_json()

        self.assertEqual(res1["results"], res2["results"])
        self.assertEqual(res1["success"], res2["success"])

    # =========================================================================
    # 3. Input Validation Contract Tests
    # =========================================================================

    def test_08_reject_empty_body(self):
        """Verify 400 Bad Request when request body is empty."""
        response = self.client.post("/api/predict", data="", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"]["code"], "INVALID_JSON_BODY")

    def test_09_reject_non_json_body(self):
        """Verify 400 Bad Request when body is not valid JSON."""
        response = self.client.post("/api/predict", data="Not valid JSON", content_type="text/plain")
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])

    def test_10_reject_missing_features_key(self):
        """Verify 400 Bad Request when 'features' top-level key is omitted."""
        payload = {"data": {"ph": 7.0}}
        response = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "MISSING_FEATURES_OBJECT")

    def test_11_reject_non_dict_features(self):
        """Verify 400 Bad Request when 'features' is an array or primitive."""
        payload = {"features": [7.0, 180.0, 18500.0]}
        response = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURES_STRUCTURE")

    def test_12_reject_missing_feature_key(self):
        """Verify 400 Bad Request when a canonical feature is omitted."""
        features = dict(self.valid_payload["features"])
        del features["Turbidity"]  # Omit Turbidity
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_KEYS")
        self.assertIn("Turbidity", data["error"]["details"])

    def test_13_reject_unexpected_extra_feature(self):
        """Verify 400 Bad Request when an extra feature is supplied."""
        features = dict(self.valid_payload["features"])
        features["coliform_bacteria"] = 0.0  # Extra feature
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_KEYS")
        self.assertIn("coliform_bacteria", data["error"]["details"])

    def test_14_reject_misspelled_feature_name(self):
        """Verify 400 Bad Request when a feature name is misspelled or has wrong casing."""
        features = dict(self.valid_payload["features"])
        del features["ph"]
        features["PH"] = 7.2  # Uppercase PH is invalid
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_KEYS")
        self.assertIn("ph", data["error"]["details"])
        self.assertIn("PH", data["error"]["details"])

    def test_15_reject_boolean_values(self):
        """Verify boolean values are rejected as invalid numeric measurements."""
        features = dict(self.valid_payload["features"])
        features["ph"] = True  # Boolean instead of float
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_VALUES")
        self.assertIn("ph", data["error"]["details"])

    def test_16_reject_non_numeric_strings(self):
        """Verify non-numeric string values are rejected."""
        features = dict(self.valid_payload["features"])
        features["Solids"] = "high"  # Non-numeric string
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_VALUES")
        self.assertIn("Solids", data["error"]["details"])

    def test_17_reject_infinite_values(self):
        """Verify infinite values are rejected."""
        features = dict(self.valid_payload["features"])
        features["Chloramines"] = 1e309  # Python parses as inf
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"features": features}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"]["code"], "INVALID_FEATURE_VALUES")
        self.assertIn("Chloramines", data["error"]["details"])

    # =========================================================================
    # 4. Model Information Endpoint Tests
    # =========================================================================

    def test_18_model_info_endpoint(self):
        """Verify GET /api/models returns sanitized metadata without leaked internals."""
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        info = data["data"]

        self.assertEqual(info["manifest_version"], "1.0.0")
        self.assertEqual(info["feature_count"], 9)
        self.assertEqual(info["canonical_features"], list(CANONICAL_FEATURES))

        # Check model configurations
        models = info["models"]
        self.assertIn("logistic_regression", models)
        self.assertIn("svm", models)
        self.assertIn("random_forest", models)

        self.assertEqual(models["logistic_regression"]["candidate_id"], "LR-2-Stage6")
        self.assertEqual(models["logistic_regression"]["decision_threshold"], 0.5)
        self.assertEqual(models["logistic_regression"]["calibration_status"], "uncalibrated")

        self.assertEqual(models["svm"]["candidate_id"], "SVM-3-Stage6")
        self.assertEqual(models["svm"]["role"], "primary")
        self.assertEqual(models["svm"]["decision_threshold"], -0.28)
        self.assertEqual(models["svm"]["score_type"], "raw_decision_margin")

        self.assertEqual(models["random_forest"]["candidate_id"], "RF-Reg-SoftLeaf-Stage6")
        self.assertEqual(models["random_forest"]["scoring_mode"], "soft_leaf")
        self.assertEqual(models["random_forest"]["decision_threshold"], 0.47)
        self.assertEqual(models["random_forest"]["calibration_status"], "uncalibrated")
        self.assertTrue(models["random_forest"]["hard_vote_comparison_available"])
        self.assertEqual(models["random_forest"]["hyperparameters"]["max_depth"], 12)
        self.assertEqual(models["random_forest"]["hyperparameters"]["min_samples_leaf"], 3)
        self.assertEqual(models["random_forest"]["hyperparameters"]["max_features"], 4)
        self.assertIn("disclaimer", info)

        # Crucial: verify internal weights and tree nodes are NOT exposed
        json_str = json.dumps(data)
        self.assertNotIn("support_vectors", json_str)
        self.assertNotIn("weights", json_str)
        self.assertNotIn("trees", json_str)
        self.assertNotIn("D:\\", json_str)

    # =========================================================================
    # 5. Error Handling and Status Codes Tests
    # =========================================================================

    def test_19_method_not_allowed(self):
        """Verify 405 Method Not Allowed when calling an endpoint with wrong method."""
        # GET on /api/predict is not allowed
        response = self.client.get("/api/predict")
        self.assertEqual(response.status_code, 405)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"]["code"], "METHOD_NOT_ALLOWED")

        # POST on /api/health is not allowed
        response_health = self.client.post("/api/health")
        self.assertEqual(response_health.status_code, 405)

    def test_20_not_found(self):
        """Verify 404 Not Found returns consistent error JSON."""
        response = self.client.get("/api/nonexistent_route")
        self.assertEqual(response.status_code, 404)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"]["code"], "NOT_FOUND")

    def test_21_service_unavailable_when_uninitialized(self):
        """Verify 503 Service Unavailable when model service is uninitialized."""
        # Temporarily mock uninitialized state
        orig_state = model_service._is_initialized
        try:
            model_service._is_initialized = False
            response = self.client.post(
                "/api/predict",
                data=json.dumps(self.valid_payload),
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 503)
            data = response.get_json()
            self.assertFalse(data["success"])
            self.assertEqual(data["error"]["code"], "MODEL_SERVICE_UNAVAILABLE")

            # Health check also returns 503
            health_res = self.client.get("/api/health")
            self.assertEqual(health_res.status_code, 503)
        finally:
            model_service._is_initialized = orig_state

    def test_22_rf_soft_leaf_vs_hard_vote_distinction_and_legacy_compat(self):
        """Stage 7: Verify RF soft-leaf drives prediction while hard-vote is preserved separately for legacy history."""
        import pandas as pd

        samples = [
            self.valid_payload["features"],
            {
                "ph": 6.4, "Hardness": 225.0, "Solids": 26000.0, "Chloramines": 8.5,
                "Sulfate": 280.0, "Conductivity": 490.0, "Organic_carbon": 15.0,
                "Trihalomethanes": 72.0, "Turbidity": 4.2,
            },
            {
                "ph": 7.8, "Hardness": 145.0, "Solids": 11000.0, "Chloramines": 5.5,
                "Sulfate": 350.0, "Conductivity": 360.0, "Organic_carbon": 10.0,
                "Trihalomethanes": 55.0, "Turbidity": 2.8,
            },
        ]
        saw_distinct = False
        for feat in samples:
            resp = self.client.post(
                "/api/predict",
                data=json.dumps({"features": feat}),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, 200)
            rf_res = resp.get_json()["results"]["random_forest"]
            # Legacy compatibility key must ALWAYS match hard_vote_proportion
            self.assertEqual(rf_res["class_1_vote_proportion"], rf_res["hard_vote_proportion"])
            # Deployed classification must strictly follow soft_leaf_score >= threshold (0.470)
            self.assertEqual(rf_res["predicted_class"], 1 if rf_res["soft_leaf_score"] >= 0.47 else 0)
            if abs(rf_res["soft_leaf_score"] - rf_res["hard_vote_proportion"]) > 1e-4:
                saw_distinct = True

            # Verify direct ModelService scores match underlying model methods
            X_df = pd.DataFrame([feat], columns=CANONICAL_FEATURES)
            X_proc = model_service._scaler.transform(model_service._imputer.transform(X_df))
            self.assertAlmostEqual(
                rf_res["soft_leaf_score"],
                round(float(model_service._rf_model.predict_soft_leaf_proba(X_proc)[0, 1]), 5),
                places=5,
            )
            self.assertAlmostEqual(
                rf_res["hard_vote_proportion"],
                round(float(model_service._rf_model.predict_hard_vote_proba(X_proc)[0, 1]), 5),
                places=5,
            )
        self.assertTrue(saw_distinct, "Expected soft-leaf and hard-vote scores to differ on at least one sample.")


if __name__ == "__main__":
    unittest.main()
