"""Phase 7 System Integration Tests for Purity.

Covers end-to-end integration gaps not duplicated from existing unit tests:
1. Frozen preprocessing immutability & missing-value equivalence against preprocessing.json.
2. Full POST /api/predict -> MySQL persistence -> GET /api/history -> GET /api/history/<id>
   value fidelity (including nullable features and authoritative manifest model_version).
3. History pagination (limit/offset ordering, clamping, and invalid query parameter 400).
4. Database-unavailable and runtime persistence failure resilience + error sanitization
   (no credentials, SQL errors, or stack traces exposed).
5. Scope & security boundaries (CORS header for frontend origin, DELETE /api/history/<id> -> 405,
   strict input rejection for -inf/NaN/False/collections).

All live MySQL assertions execute inside an isolated temporary database
(`purity_phase7_integration_db`) and restore the original pool afterwards so
existing `purity_db` records are never modified or deleted.
"""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import mysql.connector

from backend.app import create_app
from backend.app.database.connection import DatabaseUnavailableError, db_manager
from backend.app.database.initializer import initialize_database
from backend.app.services.model_service import model_service
from backend.ml.eda import CANONICAL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_ARTIFACT = PROJECT_ROOT / "models" / "final" / "preprocessing.json"
MANIFEST_ARTIFACT = PROJECT_ROOT / "models" / "final" / "manifest.json"


class TestSystemIntegration(unittest.TestCase):
    """End-to-end integration suite spanning API, ML pipeline, and MySQL."""

    ISOLATED_DB_NAME = "purity_phase7_integration_db"

    @classmethod
    def setUpClass(cls):
        cls.app = create_app("testing", init_models=True, init_db=False)
        cls.client = cls.app.test_client()

        # Check MySQL availability without touching purity_db
        cls.orig_db_config = copy.deepcopy(db_manager._config)
        cls.orig_db_initialized = db_manager._is_initialized
        cls.orig_db_pool = db_manager._pool

        init_res = initialize_database(database=cls.ISOLATED_DB_NAME)
        cls.db_available = bool(init_res.get("success"))
        if cls.db_available:
            cls.db_available = db_manager.initialize(
                database=cls.ISOLATED_DB_NAME,
                pool_name="purity_phase7_pool",
                pool_size=3,
                force_reinit=True,
            )

        with open(PREPROCESSING_ARTIFACT, "r", encoding="utf-8") as fh:
            cls.prep_artifact = json.load(fh)
        with open(MANIFEST_ARTIFACT, "r", encoding="utf-8") as fh:
            cls.manifest_artifact = json.load(fh)

        cls.complete_features = {
            "ph": 7.18,
            "Hardness": 192.4,
            "Solids": 20450.5,
            "Chloramines": 7.05,
            "Sulfate": 328.2,
            "Conductivity": 418.6,
            "Organic_carbon": 13.4,
            "Trihalomethanes": 64.8,
            "Turbidity": 3.55,
        }

    @classmethod
    def tearDownClass(cls):
        # Drop ONLY the isolated integration test database and restore pool state
        if cls.db_available:
            try:
                conn = mysql.connector.connect(
                    host=cls.app.config["DB_HOST"],
                    port=cls.app.config["DB_PORT"],
                    user=cls.app.config["DB_USER"],
                    password=cls.app.config["DB_PASSWORD"],
                    autocommit=True,
                )
                cur = conn.cursor()
                try:
                    cur.execute(f"DROP DATABASE IF EXISTS `{cls.ISOLATED_DB_NAME}`;")
                finally:
                    cur.close()
                    conn.close()
            except Exception:
                pass

        # Restore previous db_manager state cleanly
        db_manager._config = cls.orig_db_config
        db_manager._is_initialized = cls.orig_db_initialized
        db_manager._pool = cls.orig_db_pool

    # =========================================================================
    # 1. Preprocessing Immutability & Imputation Integration
    # =========================================================================

    def test_01_frozen_preprocessing_not_mutated_by_extreme_inputs(self):
        """Verify incoming prediction samples never refit or mutate saved imputer/scaler stats."""
        imp_before = copy.deepcopy(model_service._imputer.statistics_)
        means_before = copy.deepcopy(model_service._scaler.mean_)
        scales_before = copy.deepcopy(model_service._scaler.scale_)

        extreme_payload = {
            "features": {
                "ph": 13.9,
                "Hardness": 9999.0,
                "Solids": 999999.0,
                "Chloramines": 0.01,
                "Sulfate": None,
                "Conductivity": 12000.0,
                "Organic_carbon": 80.0,
                "Trihalomethanes": None,
                "Turbidity": 0.05,
            }
        }
        res = self.client.post(
            "/api/predict",
            data=json.dumps(extreme_payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["success"])

        self.assertEqual(model_service._imputer.statistics_, imp_before)
        self.assertEqual(model_service._scaler.mean_, means_before)
        self.assertEqual(model_service._scaler.scale_, scales_before)

    def test_02_null_and_empty_inputs_match_frozen_training_means_exactly(self):
        """Verify null/empty features produce identical model outputs to frozen training means."""
        train_means = self.prep_artifact["imputation"]["statistics"]

        missing_payload = {
            "features": {
                **self.complete_features,
                "ph": None,
                "Sulfate": "",
                "Trihalomethanes": None,
            }
        }
        explicit_mean_payload = {
            "features": {
                **self.complete_features,
                "ph": train_means["ph"],
                "Sulfate": train_means["Sulfate"],
                "Trihalomethanes": train_means["Trihalomethanes"],
            }
        }

        res_missing = self.client.post(
            "/api/predict",
            data=json.dumps(missing_payload),
            content_type="application/json",
        )
        res_explicit = self.client.post(
            "/api/predict",
            data=json.dumps(explicit_mean_payload),
            content_type="application/json",
        )
        self.assertEqual(res_missing.status_code, 200)
        self.assertEqual(res_explicit.status_code, 200)
        self.assertEqual(
            res_missing.get_json()["results"],
            res_explicit.get_json()["results"],
        )

    # =========================================================================
    # 2. Full Prediction -> Persistence -> History Retrieval Fidelity
    # =========================================================================

    def test_03_nullable_prediction_persisted_and_retrieved_with_exact_values(self):
        """Verify nullable inputs, all 3 model outputs, and manifest version round-trip cleanly."""
        if not self.db_available:
            self.skipTest("MySQL server is not running on localhost:3306")

        partial_features = {
            **self.complete_features,
            "ph": None,
            "Sulfate": "",
            "Trihalomethanes": None,
        }
        # Include an untrusted client model_version to confirm backend enforces manifest version
        payload = {"features": partial_features, "model_version": "spoofed-9.9.9-over-limit"}

        pred_res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(pred_res.status_code, 200)
        pred_body = pred_res.get_json()
        self.assertTrue(pred_body["success"])
        self.assertTrue(pred_body["history_saved"])
        history_id = pred_body["history_id"]
        self.assertIsInstance(history_id, int)

        detail_res = self.client.get(f"/api/history/{history_id}")
        self.assertEqual(detail_res.status_code, 200)
        record = detail_res.get_json()["record"]

        self.assertEqual(record["id"], history_id)
        self.assertEqual(record["model_version"], self.manifest_artifact["manifest_version"])

        # Nullable inputs preserved as None (not imputed values!)
        self.assertIsNone(record["features"]["ph"])
        self.assertIsNone(record["features"]["Sulfate"])
        self.assertIsNone(record["features"]["Trihalomethanes"])

        # Measured inputs match
        for key in ("Hardness", "Solids", "Chloramines", "Conductivity", "Organic_carbon", "Turbidity"):
            self.assertAlmostEqual(record["features"][key], partial_features[key], places=3)

        # Stored model outputs match prediction response exactly
        orig = pred_body["results"]
        stored = record["predictions"]
        self.assertEqual(
            stored["logistic_regression"]["predicted_class"],
            orig["logistic_regression"]["predicted_class"],
        )
        self.assertAlmostEqual(
            stored["logistic_regression"]["estimated_probability_class_1"],
            orig["logistic_regression"]["estimated_probability_class_1"],
            places=5,
        )
        self.assertEqual(stored["svm"]["predicted_class"], orig["svm"]["predicted_class"])
        self.assertAlmostEqual(
            stored["svm"]["decision_score"], orig["svm"]["decision_score"], places=5
        )
        self.assertEqual(
            stored["random_forest"]["predicted_class"],
            orig["random_forest"]["predicted_class"],
        )
        self.assertAlmostEqual(
            stored["random_forest"]["class_1_vote_proportion"],
            orig["random_forest"]["class_1_vote_proportion"],
            places=5,
        )

    def test_04_history_pagination_limit_offset_and_validation(self):
        """Verify limit/offset pagination returns disjoint descending slices and rejects bad params."""
        if not self.db_available:
            self.skipTest("MySQL server is not running on localhost:3306")

        # Insert 3 distinct predictions into isolated DB
        created_ids = []
        for delta in (0.1, 0.2, 0.3):
            feat = {**self.complete_features, "Turbidity": round(3.0 + delta, 2)}
            res = self.client.post(
                "/api/predict",
                data=json.dumps({"features": feat}),
                content_type="application/json",
            )
            self.assertEqual(res.status_code, 200)
            created_ids.append(res.get_json()["history_id"])

        page1 = self.client.get("/api/history?limit=2&offset=0").get_json()
        page2 = self.client.get("/api/history?limit=2&offset=2").get_json()

        self.assertTrue(page1["success"])
        self.assertEqual(page1["limit"], 2)
        self.assertEqual(page1["offset"], 0)
        self.assertEqual(page1["count"], 2)
        self.assertGreaterEqual(page1["total"], 3)

        ids_p1 = [r["id"] for r in page1["history"]]
        ids_p2 = [r["id"] for r in page2["history"]]
        # Newest record appears first and pages do not overlap
        self.assertEqual(ids_p1[0], created_ids[-1])
        self.assertTrue(set(ids_p1).isdisjoint(set(ids_p2)))

        # Invalid query parameters return 400
        bad_res = self.client.get("/api/history?limit=abc&offset=0")
        self.assertEqual(bad_res.status_code, 400)
        self.assertEqual(bad_res.get_json()["error"]["code"], "INVALID_QUERY_PARAMS")

    # =========================================================================
    # 3. Database Failure Resilience & Error Sanitization
    # =========================================================================

    def test_05_runtime_save_failure_returns_valid_prediction_without_leaking_internals(self):
        """Verify runtime DB write exception still returns 200 with history_saved=False."""
        if not self.db_available:
            self.skipTest("MySQL server is not running on localhost:3306")

        secret_msg = "Access denied for user 'secret_root'@'localhost' (using password: YES)"
        with patch(
            "backend.app.routes.prediction.save_prediction",
            side_effect=RuntimeError(secret_msg),
        ):
            res = self.client.post(
                "/api/predict",
                data=json.dumps({"features": self.complete_features}),
                content_type="application/json",
            )

        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body["success"])
        self.assertFalse(body["history_saved"])
        self.assertNotIn("history_id", body)
        self.assertIn("results", body)
        raw_text = json.dumps(body)
        self.assertNotIn("secret_root", raw_text)
        self.assertNotIn("password", raw_text.lower())

    def test_06_history_detail_and_list_sanitize_database_errors(self):
        """Verify DB exceptions on history endpoints return clean 503 JSON without credential leaks."""
        if not self.db_available:
            self.skipTest("MySQL server is not running on localhost:3306")

        secret_err = DatabaseUnavailableError("Failed with password=super_secret_pw host=10.0.0.5")
        with patch(
            "backend.app.routes.history.get_prediction_history",
            side_effect=secret_err,
        ):
            list_res = self.client.get("/api/history")
        self.assertEqual(list_res.status_code, 503)
        list_text = json.dumps(list_res.get_json())
        self.assertEqual(list_res.get_json()["error"]["code"], "DATABASE_UNAVAILABLE")
        self.assertNotIn("super_secret_pw", list_text)

        with patch(
            "backend.app.routes.history.get_prediction_by_id",
            side_effect=secret_err,
        ):
            detail_res = self.client.get("/api/history/1")
        self.assertEqual(detail_res.status_code, 503)
        detail_text = json.dumps(detail_res.get_json())
        self.assertEqual(detail_res.get_json()["error"]["code"], "DATABASE_UNAVAILABLE")
        self.assertNotIn("super_secret_pw", detail_text)

    # =========================================================================
    # 4. Input Edge Cases, Frontend Contract & Scope Boundaries
    # =========================================================================

    def test_07_reject_negative_inf_nan_false_and_nested_objects(self):
        """Verify strict rejection of -inf, NaN, False, and structured payloads."""
        invalid_cases = [
            ("ph", float("-inf")),
            ("Hardness", float("nan")),
            ("Solids", False),
            ("Chloramines", [7.0]),
            ("Sulfate", {"value": 300}),
            ("Turbidity", "3.5; DROP TABLE prediction_history;"),
        ]
        for key, bad_val in invalid_cases:
            features = {**self.complete_features, key: bad_val}
            res = self.client.post(
                "/api/predict",
                data=json.dumps({"features": features}),
                content_type="application/json",
            )
            self.assertEqual(res.status_code, 400, f"Expected 400 for {key}={bad_val!r}")
            body = res.get_json()
            self.assertFalse(body["success"])
            self.assertEqual(body["error"]["code"], "INVALID_FEATURE_VALUES")
            self.assertIn(key, body["error"]["details"])

    def test_08_cors_frontend_contract_and_no_delete_endpoint(self):
        """Verify CORS allows frontend origin, /api/models matches manifest, and DELETE is disallowed."""
        models_res = self.client.get(
            "/api/models", headers={"Origin": "http://localhost:5173"}
        )
        self.assertEqual(models_res.status_code, 200)
        self.assertEqual(
            models_res.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:5173",
        )
        info = models_res.get_json()["data"]
        self.assertEqual(info["canonical_features"], list(CANONICAL_FEATURES))
        self.assertEqual(info["manifest_version"], self.manifest_artifact["manifest_version"])
        self.assertEqual(
            info["preprocessing"]["training_records_used"],
            self.manifest_artifact["preprocessing_artifact"]["training_records_used"],
        )

        # Scope boundary: history deletion must NOT exist
        del_res = self.client.delete("/api/history/1")
        self.assertEqual(del_res.status_code, 405)
        self.assertEqual(del_res.get_json()["error"]["code"], "METHOD_NOT_ALLOWED")


if __name__ == "__main__":
    unittest.main()
