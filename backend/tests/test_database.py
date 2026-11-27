"""Comprehensive automated tests for Phase 6.2 Automatic MySQL Database Initialization.

Tests the 8 specific initialization requirements:
1. Database does not exist – created successfully.
2. Database already exists – reused without deleting records.
3. Required table does not exist – created successfully.
4. Required table already exists – reused safely.
5. MySQL server unavailable – handled gracefully.
6. Insufficient database creation permissions – reported clearly.
7. Repeated initialization – no duplicate or destructive operations.
8. Existing prediction history – preserved after application restart.

Plus repository retrieval and REST API integration endpoints:
9. Automatic prediction persistence (POST /api/predict returning history_saved and history_id).
10. History list endpoint with pagination (GET /api/history).
11. History record detail endpoint (GET /api/history/<id> returning 404 for unknown IDs).
12. Health check endpoint distinguishing models and database readiness.
13. Prediction resilience when database is offline.
"""

import json
from unittest.mock import MagicMock, patch
import unittest

import mysql.connector
from mysql.connector import Error as MySQLError

from backend.app import create_app
from backend.app.database.connection import db_manager, get_db_connection
from backend.app.database.initializer import initialize_database
from backend.app.repositories.prediction_repository import (
    get_prediction_by_id,
    get_prediction_history,
    save_prediction,
)


class TestAutomaticDatabaseInitialization(unittest.TestCase):
    """Test suite for automatic database initialization and prediction history persistence."""

    TEST_DB_NAME = "purity_autoinit_test_db"

    @classmethod
    def setUpClass(cls):
        """Set up Flask test client and verify MySQL connectivity."""
        cls.app = create_app("testing", init_models=True, init_db=True)
        cls.client = cls.app.test_client()
        cls.db_available = db_manager.is_connected

        cls.sample_features = {
            "ph": 7.25,
            "Hardness": 185.0,
            "Solids": 19500.0,
            "Chloramines": 6.95,
            "Sulfate": 315.0,
            "Conductivity": 425.0,
            "Organic_carbon": 12.8,
            "Trihalomethanes": 63.0,
            "Turbidity": 3.4,
        }

        cls.sample_results = {
            "logistic_regression": {
                "predicted_class": 0,
                "predicted_label": "Non-potable",
                "estimated_probability_class_1": 0.38421,
            },
            "svm": {
                "predicted_class": 0,
                "predicted_label": "Non-potable",
                "decision_score": -0.21953,
            },
            "random_forest": {
                "predicted_class": 1,
                "predicted_label": "Potable",
                "class_1_vote_proportion": 0.52000,
            },
        }

    @classmethod
    def tearDownClass(cls):
        """Clean up isolated test database after testing."""
        if cls.db_available:
            try:
                conn = mysql.connector.connect(
                    host="localhost", port=3306, user="root", password="", autocommit=True
                )
                cur = conn.cursor()
                cur.execute(f"DROP DATABASE IF EXISTS `{cls.TEST_DB_NAME}`;")
                cur.close()
                conn.close()
            except Exception:
                pass

    def setUp(self):
        """Skip live MySQL tests if MySQL server is offline."""
        if not self.db_available:
            self.skipTest("MySQL server is not running on localhost:3306")

    # =========================================================================
    # Requirement 1: Database does not exist – created successfully
    # =========================================================================
    def test_01_autoinit_database_does_not_exist_created_successfully(self):
        """Verify automatic creation of database and tables when database is missing."""
        # Ensure test database does not exist initially
        conn = mysql.connector.connect(
            host="localhost", port=3306, user="root", password="", autocommit=True
        )
        cur = conn.cursor()
        cur.execute(f"DROP DATABASE IF EXISTS `{self.TEST_DB_NAME}`;")
        cur.close()
        conn.close()

        # Execute automatic initialization
        result = initialize_database(database=self.TEST_DB_NAME)
        self.assertTrue(result["success"])
        self.assertTrue(result["database_created"])
        self.assertIn("prediction_history", result["tables_verified"])

        # Verify in MySQL
        conn2 = mysql.connector.connect(
            host="localhost", port=3306, user="root", password="", database=self.TEST_DB_NAME
        )
        cur2 = conn2.cursor()
        cur2.execute("SHOW TABLES;")
        tables = {r[0] for r in cur2.fetchall()}
        cur2.close()
        conn2.close()
        self.assertIn("prediction_history", tables)

    # =========================================================================
    # Requirement 2: Database already exists – reused without deleting records
    # =========================================================================
    def test_02_autoinit_database_already_exists_reused_without_deleting_records(self):
        """Verify initialization reuses existing database without deleting records."""
        # Insert a test record in the test database
        conn = mysql.connector.connect(
            host="localhost", port=3306, user="root", password="", database=self.TEST_DB_NAME, autocommit=True
        )
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO prediction_history (
                ph, lr_predicted_class, lr_estimated_probability,
                svm_predicted_class, svm_decision_score,
                rf_predicted_class, rf_vote_proportion
            ) VALUES (7.25, 0, 0.4, 0, -0.2, 0, 0.3)"""
        )
        inserted_id = cur.lastrowid
        cur.close()
        conn.close()

        # Run initialization again on the same database
        result = initialize_database(database=self.TEST_DB_NAME)
        self.assertTrue(result["success"])
        self.assertFalse(result["database_created"])  # Was not re-created

        # Verify the record is still present
        conn2 = mysql.connector.connect(
            host="localhost", port=3306, user="root", password="", database=self.TEST_DB_NAME
        )
        cur2 = conn2.cursor()
        cur2.execute("SELECT id, ph FROM prediction_history WHERE id = %s", (inserted_id,))
        row = cur2.fetchone()
        cur2.close()
        conn2.close()

        self.assertIsNotNone(row)
        self.assertAlmostEqual(float(row[1]), 7.25, places=2)

    # =========================================================================
    # Requirement 3: Required table does not exist – created successfully
    # =========================================================================
    def test_03_autoinit_required_table_does_not_exist_created_successfully(self):
        """Verify automatic creation of missing required table in existing database."""
        # Drop prediction_history table intentionally
        conn = mysql.connector.connect(
            host="localhost", port=3306, user="root", password="", database=self.TEST_DB_NAME, autocommit=True
        )
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS `prediction_history`;")
        cur.close()
        conn.close()

        # Run initialization
        result = initialize_database(database=self.TEST_DB_NAME)
        self.assertTrue(result["success"])
        self.assertIn("prediction_history", result["created_tables"])
        self.assertIn("prediction_history", result["tables_verified"])

    # =========================================================================
    # Requirement 4: Required table already exists – reused safely
    # =========================================================================
    def test_04_autoinit_required_table_already_exists_reused_safely(self):
        """Verify existing tables are safely reused without error or recreation."""
        result = initialize_database(database=self.TEST_DB_NAME)
        self.assertTrue(result["success"])
        # All tables already exist, so created_tables should be empty
        self.assertEqual(len(result["created_tables"]), 0)
        self.assertIn("prediction_history", result["tables_verified"])

    # =========================================================================
    # Requirement 5: MySQL server unavailable – handled gracefully
    # =========================================================================
    def test_05_autoinit_mysql_server_unavailable_handled_gracefully(self):
        """Verify initialization handles offline MySQL server gracefully without raising unhandled errors."""
        # Attempt connection to invalid port
        result = initialize_database(host="localhost", port=59998, database=self.TEST_DB_NAME)
        self.assertFalse(result["success"])
        self.assertEqual(result["error_type"], "SERVER_UNAVAILABLE")
        self.assertIn("unreachable", result["message"].lower())

    # =========================================================================
    # Requirement 6: Insufficient database creation permissions – reported clearly
    # =========================================================================
    def test_06_autoinit_insufficient_permissions_reported_clearly(self):
        """Verify permission errors (errno 1044) are caught and reported with clear diagnostics."""
        with patch("mysql.connector.connect") as mock_connect:
            mock_conn = MagicMock()
            mock_cursor = MagicMock()
            mock_connect.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor

            # Simulate SHOW DATABASES returns empty (db does not exist)
            mock_cursor.fetchone.return_value = None

            # Simulate CREATE DATABASE raises MySQL error 1044 (Access denied for database creation)
            permission_error = MySQLError(msg="Access denied for user to database", errno=1044)
            mock_cursor.execute.side_effect = [
                None,              # SHOW DATABASES
                permission_error,  # CREATE DATABASE
            ]

            result = initialize_database(user="restricted_user", database="forbidden_db")
            self.assertFalse(result["success"])
            self.assertEqual(result["error_type"], "INSUFFICIENT_PERMISSIONS")
            self.assertIn("permission", result["message"].lower())

    # =========================================================================
    # Requirement 7: Repeated initialization – no duplicate or destructive operations
    # =========================================================================
    def test_07_autoinit_repeated_initialization_idempotent(self):
        """Verify multiple consecutive initialization calls execute idempotently."""
        res1 = initialize_database(database=self.TEST_DB_NAME)
        res2 = initialize_database(database=self.TEST_DB_NAME)
        res3 = initialize_database(database=self.TEST_DB_NAME)

        self.assertTrue(res1["success"])
        self.assertTrue(res2["success"])
        self.assertTrue(res3["success"])

        # Subsequent runs should report database already existed
        self.assertFalse(res2["database_created"])
        self.assertFalse(res3["database_created"])

    # =========================================================================
    # Requirement 8: Existing prediction history – preserved after restart
    # =========================================================================
    def test_08_existing_prediction_history_preserved_after_restart(self):
        """Verify stored predictions persist across simulated server initialization restarts."""
        # Insert record via repository
        rec_id = save_prediction(
            features=self.sample_features,
            results=self.sample_results,
        )

        # Simulate application restart: execute database initialization and pool reload
        init_res = initialize_database(database=self.app.config["DB_NAME"])
        self.assertTrue(init_res["success"])
        db_manager.initialize(force_reinit=True)

        # Query the record
        retrieved = get_prediction_by_id(rec_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["id"], rec_id)
        self.assertAlmostEqual(retrieved["features"]["ph"], 7.25, places=2)
        self.assertEqual(retrieved["predictions"]["logistic_regression"]["predicted_class"], 0)
        self.assertEqual(retrieved["predictions"]["random_forest"]["predicted_class"], 1)

    # =========================================================================
    # Requirement 9 & 10: REST API Integration (POST /api/predict & GET /api/history)
    # =========================================================================
    def test_09_predict_endpoint_automatic_persistence(self):
        """Verify POST /api/predict automatically persists to prediction_history."""
        payload = {
            "features": self.sample_features,
        }
        res = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json")
        self.assertEqual(res.status_code, 200)

        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertTrue(data.get("history_saved"))
        self.assertIn("history_id", data)

        rec_id = data["history_id"]

        # Verify via GET /api/history/<id>
        detail_res = self.client.get(f"/api/history/{rec_id}")
        self.assertEqual(detail_res.status_code, 200)
        detail = detail_res.get_json()["record"]
        self.assertEqual(detail["id"], rec_id)
        self.assertIn("logistic_regression", detail["predictions"])
        self.assertIn("svm", detail["predictions"])
        self.assertIn("random_forest", detail["predictions"])

        # Verify history list endpoint includes the record
        list_res = self.client.get("/api/history?limit=10")
        self.assertEqual(list_res.status_code, 200)
        list_data = list_res.get_json()
        self.assertTrue(list_data["success"])
        self.assertGreaterEqual(list_data["total"], 1)

    def test_10_history_not_found_404(self):
        """Verify requesting non-existent record ID returns 404."""
        get_res = self.client.get("/api/history/99999999")
        self.assertEqual(get_res.status_code, 404)
        self.assertEqual(get_res.get_json()["error"]["code"], "RECORD_NOT_FOUND")

    def test_11_health_check_distinguishes_models_and_db(self):
        """Verify GET /api/health explicitly distinguishes model readiness and DB connectivity."""
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")

        # Model readiness
        self.assertIn("model_service", data)
        self.assertTrue(data["model_service"]["initialized"])

        # Database readiness
        self.assertIn("database", data)
        self.assertTrue(data["database"]["connected"])
        self.assertEqual(data["database"]["database"], self.app.config["DB_NAME"])

    def test_12_prediction_resilience_when_db_offline(self):
        """Verify POST /api/predict continues to return model predictions if database is offline."""
        orig_state = db_manager._is_initialized
        try:
            # Simulate database offline
            db_manager._is_initialized = False

            payload = {
                "features": self.sample_features,
            }
            res = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json")
            self.assertEqual(res.status_code, 200)

            data = res.get_json()
            self.assertTrue(data["success"])
            self.assertFalse(data.get("history_saved", True))  # Gracefully not saved
            self.assertIn("results", data)
            self.assertIn("logistic_regression", data["results"])
            self.assertIn("svm", data["results"])
            self.assertIn("random_forest", data["results"])

            # History list should return 503 DATABASE_UNAVAILABLE
            hist_res = self.client.get("/api/history")
            self.assertEqual(hist_res.status_code, 503)
            self.assertEqual(hist_res.get_json()["error"]["code"], "DATABASE_UNAVAILABLE")

        finally:
            db_manager._is_initialized = orig_state


if __name__ == "__main__":
    unittest.main()
