# Phase 6.2 – Automatic MySQL Database Initialization and Prediction History Persistence Documentation

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Module:** MySQL Persistence Engine & Automatic Database Initialization  
**Status:** Completed, Verified, and Tested  
**Date:** November 2026  

---

## 1. Executive Summary and Architecture

Phase 6.2 integrates MySQL/MariaDB database persistence into the Purity backend, focusing strictly on automatic database initialization and prediction history persistence.

### Key Capabilities:
1. **Zero Manual Setup:** Eliminates any requirement to create the database or execute SQL scripts manually in phpMyAdmin or the MySQL shell.
2. **Automatic Lifecycle Initialization:** When the Flask application boots (`create_app`), the backend connects to the MySQL server, creates the configured database (`purity_db`) if it does not exist, creates the missing `prediction_history` table using idempotent DDL, and establishes a thread-safe connection pool.
3. **Automatic Prediction Persistence:** Every successful prediction request (`POST /api/predict`) automatically persists the 9 raw input measurements and predictions from all three finalized models (Logistic Regression, SVM, Random Forest) to `prediction_history`.
4. **Decoupled Offline Resilience:** If the MySQL database server is offline or unreachable, water quality inference continues to operate without failure, returning all predictions with `history_saved: false`.
5. **Standardized Retrieval Endpoints:** RESTful endpoints provide paginated history retrieval (`GET /api/history`) and single-assessment inspection (`GET /api/history/<id>`). No deletion or user-management endpoints are exposed.

```text
backend/
├── app/
│   ├── __init__.py                  # Application Factory running autoinit on startup
│   ├── config.py                    # Environment configuration (DB_HOST, DB_PORT, etc.)
│   ├── database/
│   │   ├── __init__.py              # Database package exports
│   │   ├── connection.py            # Thread-safe MySQL connection pool manager
│   │   ├── initializer.py           # Startup database & table initialization engine
│   │   └── schema.sql               # Canonical standalone DDL reference script
│   ├── repositories/
│   │   ├── __init__.py              # DAO package exports
│   │   └── prediction_repository.py # Persistence and retrieval for prediction_history
│   └── routes/
│       ├── __init__.py              # Blueprint aggregation under /api prefix
│       ├── health.py                # GET /api/health (decoupled model & DB status)
│       ├── history.py               # GET /api/history assessment retrieval endpoints
│       ├── model_info.py            # GET /api/models (metadata inspection)
│       └── prediction.py            # POST /api/predict (inference + automatic persistence)
├── database/
│   ├── __init__.py                  # Backward-compatibility alias
│   ├── connection.py                # Backward-compatibility alias
│   ├── init_db.py                   # Standalone CLI initialization runner
│   └── schema.sql                   # Equivalent standalone DDL reference script
├── tests/
│   ├── test_api.py                  # Phase 6.1 API test suite (21 tests)
│   └── test_database.py             # Phase 6.2 Database autoinit test suite (12 tests)
└── .env.example                     # Environment template with MySQL variables
```

---

## 2. Final Database Schema and Live Database Status

The approved schema is defined in [backend/app/database/schema.sql](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/schema.sql) and mirrored in [backend/database/schema.sql](file:///d:/8TH%20SEM/project%20III/purity/backend/database/schema.sql).

### 2.1. Standalone DDL Definition
```sql
CREATE DATABASE IF NOT EXISTS `purity_db`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `purity_db`;

-- ----------------------------------------------------------------------------
-- Prediction History Table (Canonical 9 parameters + 3 model outputs)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `prediction_history` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  -- Canonical nine physicochemical parameters (nullable to preserve missing measurements)
  `ph` DECIMAL(8, 4) NULL,
  `hardness` DECIMAL(10, 4) NULL,
  `solids` DECIMAL(12, 4) NULL,
  `chloramines` DECIMAL(10, 4) NULL,
  `sulfate` DECIMAL(10, 4) NULL,
  `conductivity` DECIMAL(10, 4) NULL,
  `organic_carbon` DECIMAL(10, 4) NULL,
  `trihalomethanes` DECIMAL(10, 4) NULL,
  `turbidity` DECIMAL(10, 4) NULL,

  -- Logistic Regression outputs (LR-2)
  `lr_predicted_class` TINYINT NOT NULL,
  `lr_estimated_probability` DECIMAL(10, 5) NOT NULL,

  -- Support Vector Machine outputs (SVM-3)
  `svm_predicted_class` TINYINT NOT NULL,
  `svm_decision_score` DECIMAL(10, 5) NOT NULL,

  -- Random Forest outputs (RF-Base)
  `rf_predicted_class` TINYINT NOT NULL,
  `rf_vote_proportion` DECIMAL(10, 5) NOT NULL,

  -- Model / Artifact metadata version
  `model_version` VARCHAR(20) NOT NULL DEFAULT '1.0.0',

  INDEX `idx_pred_hist_created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

### 2.2. Live Schema Inspection Results

Inspection of `purity_db.prediction_history` on the active MariaDB 10.4.32 instance confirms:
- **Columns:** Exactly 18 columns (`id`, `created_at`, 9 nullable physicochemical features, `lr_predicted_class`, `lr_estimated_probability`, `svm_predicted_class`, `svm_decision_score`, `rf_predicted_class`, `rf_vote_proportion`, `model_version`).
- **Nullability:** All nine physicochemical columns are `NULL=YES`, strictly preserving missing field measurements.
- **Continuous Scores & Decisions:** All model prediction outputs and margins are stored in exact precision (`DECIMAL(10,5)`).
- **Indexes:** Primary key index on `id` and secondary index `idx_pred_hist_created_at` on `created_at`. No unapproved indexes exist.

### 2.3. Disclosure of Legacy Database Objects

A live inspection of `purity_db` revealed the presence of tables from earlier exploratory sessions:
- `users`
- `predictions`
- `standards_evaluations`
- `water_samples`

**Impact Assessment and Non-Destructive Handling:**
In accordance with non-destructive principles, these legacy tables were **not dropped or altered**:
1. The current application code (`initializer.py`, `prediction_repository.py`, and Flask routes) does not query, reference, or depend on any of these legacy tables.
2. No foreign key constraints link `prediction_history` to any of these tables.
3. Their presence has zero effect on application execution, test suite discovery, or database queries.

---

## 3. Automatic Initialization Workflow

Automatic initialization is implemented in [initializer.py](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/initializer.py) and executed during `create_app` in [backend/app/\_\_init\_\_.py](file:///d:/8TH%20SEM/project%20III/purity/backend/app/__init__.py).

```mermaid
flowchart TD
    A[Flask Application Startup] --> B[Read DB Settings from Environment]
    B --> C[Connect to MySQL Server with database=None]
    C -->|Connection Failure| D[Log Diagnostic: SERVER_UNAVAILABLE; Backend continues]
    C -->|Connected| E[SHOW DATABASES LIKE db_name]
    E -->|Database Missing| F[CREATE DATABASE IF NOT EXISTS db_name]
    E -->|Database Exists| G[Reuse Existing Database]
    F -->|Insufficient Permission errno 1044| H[Log Error: INSUFFICIENT_PERMISSIONS]
    F -->|Success| G
    G --> I[USE db_name]
    I --> J[SHOW TABLES]
    J --> K[Check prediction_history]
    K -->|Table Missing| L[CREATE TABLE IF NOT EXISTS]
    K -->|Table Exists| M[Preserve Table and Existing Records]
    L --> N[Verify Table via SHOW TABLES]
    M --> N
    N --> O[Initialize Connection Pool DatabaseConnectionManager]
    O --> P[Application Ready to Serve Requests]
```

### Key Safety Guarantees:
1. **Non-Destructive:** Does not drop or delete existing databases, tables, or records.
2. **Idempotent:** Safe to run repeatedly across application restarts without error or data duplication.
3. **No Hardcoded Credentials:** Host, port, user, password, and database name are read dynamically from configuration.

---

## 4. Connection Management and Pooling

Implemented in [connection.py](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/connection.py):
- **Singleton Manager:** `DatabaseConnectionManager` (exported as `db_manager`).
- **Connection Pool:** Uses `mysql.connector.pooling.MySQLConnectionPool`.
- **Scoped Execution:** Endpoints acquire connections via `with get_db_connection() as conn:`. Commits are automated on completion; exceptions trigger automatic rollback before returning the connection to the pool.

---

## 5. REST API Endpoints

### 5.1. Multimodel Prediction with Automatic Persistence: `POST /api/predict`
Accepts 9 physicochemical measurements, validates the schema, computes predictions from all three finalized models, and automatically attempts database persistence.

**Request Payload:**
```json
{
  "features": {
    "ph": 7.25,
    "Hardness": 185.0,
    "Solids": 19500.0,
    "Chloramines": 6.95,
    "Sulfate": 315.0,
    "Conductivity": 425.0,
    "Organic_carbon": 12.8,
    "Trihalomethanes": 63.0,
    "Turbidity": 3.4
  }
}
```

**Response `200 OK` (Database Online):**
```json
{
  "success": true,
  "history_saved": true,
  "history_id": 21,
  "results": {
    "logistic_regression": {
      "candidate_id": "LR-2",
      "estimated_probability_class_1": 0.38421,
      "model_name": "Logistic Regression",
      "predicted_class": 0,
      "predicted_label": "Non-potable"
    },
    "svm": {
      "candidate_id": "SVM-3",
      "decision_score": -0.61204,
      "model_name": "Support Vector Machine",
      "predicted_class": 0,
      "predicted_label": "Non-potable"
    },
    "random_forest": {
      "candidate_id": "RF-Base",
      "class_1_vote_proportion": 0.41000,
      "model_name": "Random Forest",
      "predicted_class": 0,
      "predicted_label": "Non-potable"
    }
  }
}
```

**Response `200 OK` (Database Offline):**
When the MySQL server is unreachable, predictions remain fully intact, indicating `history_saved: false`:
```json
{
  "success": true,
  "history_saved": false,
  "results": {
    "logistic_regression": { ... },
    "svm": { ... },
    "random_forest": { ... }
  }
}
```

### 5.2. Prediction History List: `GET /api/history`
- **Query Parameters:** `limit` (int, default 50, max 100), `offset` (int, default 0).
- **Response `200 OK`:**
```json
{
  "success": true,
  "total": 21,
  "limit": 50,
  "offset": 0,
  "count": 21,
  "history": [
    {
      "id": 21,
      "created_at": "2026-11-27T14:24:15",
      "model_version": "1.0.0",
      "features": {
        "ph": 7.35,
        "Hardness": 190.0,
        "Solids": 18000.0,
        "Chloramines": 6.8,
        "Sulfate": 320.0,
        "Conductivity": 430.0,
        "Organic_carbon": 12.2,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.1
      },
      "predictions": {
        "logistic_regression": {
          "model_name": "Logistic Regression",
          "candidate_id": "LR-2",
          "predicted_class": 0,
          "predicted_label": "Non-potable",
          "estimated_probability_class_1": 0.38421
        },
        "svm": {
          "model_name": "Support Vector Machine",
          "candidate_id": "SVM-3",
          "predicted_class": 0,
          "predicted_label": "Non-potable",
          "decision_score": -0.61204
        },
        "random_forest": {
          "model_name": "Random Forest",
          "candidate_id": "RF-Base",
          "predicted_class": 0,
          "predicted_label": "Non-potable",
          "class_1_vote_proportion": 0.41000
        }
      }
    }
  ]
}
```

### 5.3. Prediction Detail: `GET /api/history/<record_id>`
- **Response `200 OK`:** Returns individual assessment record dictionary formatted identically to items in history list.
- **Response `404 Not Found`:** Returns standardized error:
```json
{
  "success": false,
  "error": {
    "code": "RECORD_NOT_FOUND",
    "message": "Assessment record with ID 99999999 was not found."
  }
}
```

### 5.4. Decoupled Health Check: `GET /api/health`
Explicitly distinguishes model availability from database connectivity:
```json
{
  "backend": "operational",
  "database": {
    "connected": true,
    "database": "purity_db",
    "database_type": "MySQL / MariaDB",
    "host": "localhost",
    "pool_active": true,
    "port": 3306
  },
  "model_service": {
    "initialized": true,
    "models_loaded": {
      "logistic_regression": true,
      "random_forest": true,
      "svm": true
    }
  },
  "status": "healthy",
  "success": true
}
```

---

## 6. Verification and Regression Testing

Automated verification is maintained in [backend/tests/test_database.py](file:///d:/8TH%20SEM/project%20III/purity/backend/tests/test_database.py).

### 6.1. Database Test Category Breakdown (12 Tests)

| # | Test Method | Test Execution Type | Target Behavior | Result |
|:---:|:---|:---:|:---|:---:|
| 1 | `test_01_autoinit_database_does_not_exist` | **Actual MySQL** | Database creation on missing DB | **PASS** |
| 2 | `test_02_autoinit_database_already_exists` | **Actual MySQL** | Safe reuse of existing database | **PASS** |
| 3 | `test_03_autoinit_required_table_does_not_exist` | **Actual MySQL** | Table creation on missing table | **PASS** |
| 4 | `test_04_autoinit_required_table_already_exists` | **Actual MySQL** | Safe reuse of existing table | **PASS** |
| 5 | `test_05_autoinit_mysql_server_unavailable` | **Live Port Probe** | Offline server handling (unreachable port 59998) | **PASS** |
| 6 | `test_06_autoinit_insufficient_permissions` | **Mocked Error** | Insufficient permission diagnostic (errno 1044) | **PASS** |
| 7 | `test_07_autoinit_repeated_initialization` | **Actual MySQL** | Multiple consecutive startup idempotence | **PASS** |
| 8 | `test_08_existing_prediction_history_preserved` | **Actual MySQL** | Data persistence across simulated server restarts | **PASS** |
| 9 | `test_09_predict_endpoint_automatic_persistence` | **Actual MySQL** | Automatic persistence on POST /api/predict | **PASS** |
| 10 | `test_10_history_not_found_404` | **Actual MySQL** | 404 RECORD_NOT_FOUND response | **PASS** |
| 11 | `test_11_health_check_distinguishes_models_and_db` | **Actual MySQL** | Health check decoupling verification | **PASS** |
| 12 | `test_12_prediction_resilience_when_db_offline` | **Simulated Offline** | Model inference when DB is uninitialized | **PASS** |

### 6.2. Full Regression Suite Results (269 Tests)

Executing `python -m unittest discover -s backend -v`:
- **Discovered Tests:** 269
- **Executed Tests:** 269
- **Passed Tests:** 269 (100%)
- **Failed Tests:** 0
- **Errors:** 0
- **Skipped Tests:** 0
- **Execution Time:** ~12.7 seconds

#### Exact Discovered Module Breakdown:

| Module Path | Category | Discovered Tests | Status |
|:---|:---:|:---:|:---:|
| `backend.ml.test_algorithm_compatibility` | Phase 2–5 ML | 17 | **PASS** |
| `backend.ml.test_data_split` | Phase 2–5 ML | 12 | **PASS** |
| `backend.ml.test_final_evaluation` | Phase 2–5 ML | 5 | **PASS** |
| `backend.ml.test_imputation` | Phase 2–5 ML | 19 | **PASS** |
| `backend.ml.test_logistic_regression` | Phase 2–5 ML | 30 | **PASS** |
| `backend.ml.test_metrics` | Phase 2–5 ML | 27 | **PASS** |
| `backend.ml.test_model_persistence` | Phase 2–5 ML | 11 | **PASS** |
| `backend.ml.test_random_forest` | Phase 2–5 ML | 56 | **PASS** |
| `backend.ml.test_scaling` | Phase 2–5 ML | 19 | **PASS** |
| `backend.ml.test_svm` | Phase 2–5 ML | 36 | **PASS** |
| `backend.ml.test_tuning` | Phase 2–5 ML | 4 | **PASS** |
| `backend.tests.test_api` | Phase 6.1 API | 21 | **PASS** |
| `backend.tests.test_database` | Phase 6.2 DB | 12 | **PASS** |
| **Total** | | **269** | **ALL PASS** |

**Subtotal Verification:**
- Phase 2–5 Machine Learning Suites: 17 + 12 + 5 + 19 + 30 + 27 + 11 + 56 + 19 + 36 + 4 = **236 tests**
- Phase 6.1 Backend API Suite: **21 tests**
- Phase 6.2 Database Integration Suite: **12 tests**
- **Grand Total:** 236 + 21 + 12 = **269 tests**
