# Phase 2 – Database and Backend Foundation: Design and Specification

**Project:** Purity – Water Quality Assessment and Management System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Phase:** 2 – Database and Backend Foundation (Design & Specification Only)  
**Document Version:** Revision 1.5 (Durable Migration State Tracking & Partial-M3 Reconciliation)  
**Document Status:** Final Revised Specification for Approval (Zero Code, Schema, or Artifact Modifications Executed)  
**Target Database Engine:** MariaDB `10.4.32` (`InnoDB`, `utf8mb4`, `utf8mb4_unicode_ci`) — XAMPP Local Instance (`purity_db`)  
**Backend Runtime:** Python 3.13.9, Flask, `flask-cors`, `mysql-connector-python`, `python-dotenv`, `werkzeug.security`, NumPy, Pandas (Custom ML Modules Only)

---

## Revision Summary

### Revision 1.5 (v1.4 → v1.5 — Incomplete Stage M3 Migration-Tracking & Reconciliation)
1. **Extended `schema_migrations` for Durable Lifecycle States (Sections 4.2, 6.1, 14.1):** Added minimal MariaDB `10.4.32`-compatible state-tracking columns (`status ENUM('in_progress','applied','failed','rollback_blocked','rollback_partial')`, `started_at`, `updated_at`, `error_message`, `details_json`, with nullable `applied_at`) so incomplete, failed, blocked, and partially rolled-back migration states are durably recorded instead of silently leaving no row.
2. **Write-Ahead Tracking & 7-State Reconciliation Procedure (Sections 9.3, 14.3):** Defined exact runner behavior for all seven Stage M3 states (*not started*, *in progress*, *applied & verified*, *failed partway*, *rollback blocked*, *rollback partial*, *rollback completed*). The runner writes `status = 'in_progress'` **before** the first DDL statement, never treats a missing `'003'` row as proof that no Stage M3 tables exist (always cross-checking `INFORMATION_SCHEMA.TABLES`), reconciles/halts on any tracking-vs-schema disagreement, and deletes `'003'` **only** after verifying 0 of 8 Stage M3 tables remain.

### Prior Revision 1.4 (v1.3 → v1.4 — Partial-M3 Safety Gate & `system_settings` Consistency)
1. **Resolved `system_settings` Rollback Conflict (Section 14.3):** Established unconditionally that `system_settings` rows are **never** deleted during rollback (even if they appear to be migration seed rows). If `system_settings` contains any records (`cnt > 0`), Stage M3 rollback **must stop** and a forward-fix migration must be used instead of dropping the table. Clarified `schema_migrations` tracking so a stage is **never** marked as fully rolled back while any of its schema objects remain.
2. **Partial Stage M3 Safety Gate via `INFORMATION_SCHEMA` (Section 14.3):** Replaced the static 8-table `UNION ALL` query (which would fail with `Table doesn't exist` if Stage M3 failed partway through) with a two-step MariaDB `10.4.32`-compatible procedure: (A) check existence of all eight Stage M3 tables via `INFORMATION_SCHEMA.TABLES`, treating missing tables as not created without skipping existing ones, and (B) run exact `SELECT COUNT(*)` only for tables that actually exist (no dynamic SQL inside MariaDB).

### Prior Revision 1.3 (v1.2 → v1.3 — Final Rollback Data-Safety Corrections)
1. **Complete 8-Table Pre-Rollback Safety Gate (Section 14.3):** Expanded the mandatory pre-rollback row-count query to cover **all eight** Stage M3 tables (`assessments`, `assessment_parameter_snapshots`, `assessment_model_results`, `water_quality_standard_versions`, `water_quality_standard_rules`, `assessment_standards_evaluations`, `activity_logs`, `system_settings`). Rollback must stop if **any** table contains records unless they are independently verified as disposable migration-only seed data and their removal is explicitly authorized.
2. **Data-Safe `system_settings` Rollback (Section 14.3):** Removed `DELETE FROM system_settings WHERE setting_key IN (...)` from Stage M4 rollback; `system_settings` rows are now **retained** during Stage M4 rollback so administrator-modified operational settings can never be silently deleted based on `setting_key` alone.

### Prior Revision 1.2 (v1.1 → v1.2 — Final Design Review Corrections)
1. **Full Precision for Model Outputs (Sections 5, 6.3, 8.1):** Changed `assessment_model_results.score_value`, `threshold_applied`, and `secondary_score_value` from `DECIMAL` to IEEE-754 `DOUBLE` (`float64`) so model scores and thresholds are stored without fixed-decimal rounding, while preserving all `score_type`, `scoring_mode`, and `calibration_status` metadata.
2. **Cryptographic Artifact Reproducibility (Sections 4.2, 5, 6.3, 7.2, 8.1):** Added `model_manifest_version`, `model_manifest_sha256`, and `preprocessing_sha256` on `assessments`, plus `model_artifact_sha256` on `assessment_model_results` (computed read-only at `ModelService` startup from `models/final/*`), guaranteeing exact historical artifact resolution and silent-replacement detection without modifying production artifacts.
3. **Explicit Immutability Enforcement & Test Matrix (Sections 7.3, 13.2):** Clearly separated mandatory application-level immutability controls (repository/service/route restrictions + required automated tests) from database-level protections (`ON DELETE RESTRICT` FKs, with triggers evaluated and deferred to avoid unnecessary complexity).
4. **Data-Safe Rollback Procedures (Section 14.3):** Replaced blanket `DELETE FROM system_settings` / `water_quality_standard_versions` with targeted `WHERE` clauses removing only migration `004` seed rows, and added mandatory pre-drop row-count safety checks before any Stage M3 `DROP TABLE`.
5. **Permanent Assessment Retention & `ON DELETE RESTRICT` Policy (Sections 5, 6.3, 7.3, 10.6, 13.2):** Explicitly established that historical assessments are permanently retained (no `DELETE /api/assessments/<id>` endpoint) and changed child FKs (`fk_snapshot_assessment`, `fk_model_results_assessment`, `fk_eval_assessment`) from `ON DELETE CASCADE` to `ON DELETE RESTRICT` to prevent accidental cascade deletion.
6. **Locked Logout Decision (Section 15.2):** Promoted the approved logout behavior (normal logout clears current browser cookie; `all_sessions: true` increments `users.auth_version`; password change, deactivation, and role change always increment `auth_version`) into Confirmed Decisions.

### Prior Revision 1.1 (v1.0 → v1.1)
1. **Confirmed Decisions Applied Throughout:** Strict assessor ownership; temporary `POST /api/predict` compatibility restricted before release; admin-only `/api/history*` with `TestingConfig`-only test compatibility; `backend/database/` and redundant legacy indexes retained in Phase 2; interactive `backend/scripts/bootstrap_admin.py` CLI.
2. **Flask Signed-Cookie Session Architecture & `auth_version`:** Clarified signed client-side cookies, added `users.auth_version`, documented full session lifecycle, and required pre-login CSRF token (`GET /api/auth/csrf` → `POST /api/auth/login`).
3. **Assessment Constraints & Full-Precision Snapshots:** Enforced `manual ⇒ sample_id IS NULL` and `registered_sample ⇒ sample_id IS NOT NULL`, upgraded snapshot raw inputs to `DOUBLE`, and aligned preprocessing docs to `models/final/preprocessing.json` (Mean Imputation + Standard Scaling).
4. **Immutable Standards Versioning & Verified Comparability:** Split into `water_quality_standard_versions` + `water_quality_standard_rules`, removed in-place limit editing, verified `Solids`/`Trihalomethanes`/`Organic_carbon` as `informational_only`, and kept microbiological disclaimer separate.
5. **MariaDB DDL Implicit-Commit Migration Strategy:** Added Stage M0–M6 checkpoints and distinguished full backup restore vs. targeted rollback.

**Remaining Unverified Technical Assumptions:** Listed explicitly in Section 15.3.

---

## 1. Executive Summary

This document defines the complete database architecture, staged non-destructive migration strategy, REST API contracts, layered backend structure, security controls, and transactional integrity design for **Phase 2** of the Purity redesign roadmap.

Purity currently operates as a single-tier Flask inference API backed by one active table (`prediction_history`, 44 rows) alongside four unreferenced legacy tables (`users`, `water_samples`, `predictions`, `standards_evaluations`) present in the live `purity_db` database. The existing backend has no authentication, no role-based access control (RBAC), no water sample registry endpoints, no standards evaluation service, and no immutable assessment history.

This specification establishes a production-grade foundation that satisfies all confirmed architectural decisions:

1. **Non-Destructive Legacy Preservation:** All five existing live tables, their indexes, and their records (`44` `prediction_history`, `4` `water_samples`, `12` `predictions`, `0` `users`, `0` `standards_evaluations`) are preserved intact. No legacy table is dropped, truncated, or silently mutated, and no legacy prediction rows are auto-migrated into new assessments or reassigned to new users.
2. **Assessment-Centric Immutable Data Model:** Introduces a normalized relational model centered on `assessments` with dedicated child tables for full-precision immutable parameter snapshots (`assessment_parameter_snapshots`), per-model ML outputs (`assessment_model_results`), immutable versioned regulatory standards (`water_quality_standard_versions` + `water_quality_standard_rules`), standards compliance snapshots (`assessment_standards_evaluations`), audit trails (`activity_logs`), and application settings (`system_settings`). Existing `users` and `water_samples` tables are safely extended with additive columns only.
3. **Scientifically Accurate ML Storage:** Preserves the exact mathematical distinctions of Purity's Stage 6/7 custom NumPy/Pandas production models (`model_release_version = "2.0.0-stage6"`) and preprocessing artifact (`models/final/preprocessing.json`, Mean Imputation + Manual Standard Scaling):
   - `LR-2-Stage6`: uncalibrated estimated sigmoid probability ($\tau = 0.500$).
   - `SVM-3-Stage6`: raw RBF decision margin (not a probability; $\tau = -0.280$).
   - `RF-Reg-SoftLeaf-Stage6`: uncalibrated soft-leaf proportion ($\tau = 0.470$), with separate hard-vote proportion recorded alongside it from identical trees.
4. **Flask Signed-Cookie Session Authentication & RBAC:** Uses Flask's built-in HMAC-signed HttpOnly session cookies augmented by a database-verified `users.auth_version` counter for immediate revocation, pre-login CSRF protection, `werkzeug.security` password hashing, and backend-enforced `admin` / `assessor` role authorization while keeping `/`, `/method`, and `/about` publicly accessible.
5. **Client-Side Print-to-PDF & CSV Reporting:** Provides structured JSON report payloads and sanitized CSV exports with zero new Python PDF dependencies and zero prohibited ML/data libraries.

---

## 2. Current Database Audit

Live read-only inspection of `purity_db` on XAMPP MariaDB `10.4.32` (`localhost:3306`, default charset `utf8mb4`, collation `utf8mb4_unicode_ci`, storage engine `InnoDB`) verified **five existing tables**.

### 2.1 Live Table Inventory & Row Counts

| Table Name | Active in Current Backend? | Exact Row Count | `AUTO_INCREMENT` | Primary Key | Foreign Keys | Notes |
|---|---|---:|---:|---|---|---|
| `prediction_history` | **Yes** (`backend/app/database/schema.sql`, `initializer.py`, `prediction_repository.py`) | **44** | 45 | `id` | None | IDs `1–44`, all `model_version='1.0.0'`, timestamps `2026-11-22` to `2026-11-27`. No user ownership. |
| `water_samples` | No (legacy; absent from `schema.sql`) | **4** | 20 | `id` | `fk_samples_user -> users(id)` (`ON DELETE SET NULL ON UPDATE CASCADE`) | Missing `updated_at`; has redundant index `idx_samples_code` duplicating `UNIQUE(sample_code)` (preserved in Phase 2). |
| `predictions` | No (legacy; absent from `schema.sql`) | **12** | 34 | `id` | `fk_predictions_sample -> water_samples(id)` (`ON DELETE CASCADE ON UPDATE CASCADE`) | 3 model rows per each of the 4 `water_samples` rows. |
| `users` | No (legacy; absent from `schema.sql`) | **0** | 1 | `id` | None | `role ENUM('user','assessor','admin') DEFAULT 'user'`; redundant index `idx_users_email` duplicating `UNIQUE(email)` (preserved in Phase 2). |
| `standards_evaluations` | No (legacy; absent from `schema.sql`) | **0** | 1 | `id` | `fk_standards_sample -> water_samples(id)` (`ON DELETE CASCADE ON UPDATE CASCADE`) | Stores `details_json LONGTEXT` without schema-level standard versioning. |

### 2.2 Detailed Verified Column & Index Summary of Existing Tables

#### `prediction_history` (Active — 44 rows)
- **Columns:** `id INT PK AI`, `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`, 9 nullable `DECIMAL` parameters (`ph DECIMAL(8,4)`, `hardness/chloramines/sulfate/conductivity/organic_carbon/trihalomethanes/turbidity DECIMAL(10,4)`, `solids DECIMAL(12,4)`), `lr_predicted_class TINYINT`, `lr_estimated_probability DECIMAL(10,5)`, `svm_predicted_class TINYINT`, `svm_decision_score DECIMAL(10,5)`, `rf_predicted_class TINYINT`, `rf_vote_proportion DECIMAL(10,5)`, `model_version VARCHAR(20) DEFAULT '1.0.0'`.
- **Indexes:** `PRIMARY (id)`, `idx_pred_hist_created_at (created_at)`.

#### `users` (Legacy — 0 rows)
- **Columns:** `id INT PK AI`, `username VARCHAR(50) UNIQUE NOT NULL`, `email VARCHAR(100) UNIQUE NOT NULL`, `password_hash VARCHAR(255) NOT NULL`, `full_name VARCHAR(100) NULL`, `role ENUM('user','assessor','admin') NOT NULL DEFAULT 'user'`, `is_active TINYINT(1) NOT NULL DEFAULT 1`, `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`, `updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP`.
- **Indexes:** `PRIMARY (id)`, `UNIQUE username`, `UNIQUE email`, `idx_users_role (role)`, `idx_users_email (email)` *(redundant; preserved untouched in Phase 2)*.

#### `water_samples` (Legacy — 4 rows)
- **Columns:** `id INT PK AI`, `sample_code VARCHAR(50) UNIQUE NOT NULL`, `user_id INT NULL`, `location_name VARCHAR(150) NULL`, `source_type VARCHAR(50) NULL`, 9 nullable `DECIMAL` parameters (`ph DECIMAL(8,4)`, `solids DECIMAL(12,4)`, remaining 7 `DECIMAL(10,4)`), `notes TEXT NULL`, `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`.
- **Indexes:** `PRIMARY (id)`, `UNIQUE sample_code`, `idx_samples_code (sample_code)` *(redundant; preserved untouched in Phase 2)*, `idx_samples_created (created_at)`, `idx_samples_source (source_type)`, `fk_samples_user (user_id)`.

#### `predictions` (Legacy — 12 rows)
- **Columns:** `id INT PK AI`, `sample_id INT NOT NULL`, `model_name VARCHAR(50) NOT NULL`, `candidate_id VARCHAR(20) NOT NULL`, `predicted_class TINYINT NOT NULL`, `predicted_label VARCHAR(20) NOT NULL`, `continuous_score_type VARCHAR(40) NOT NULL`, `continuous_score_value DECIMAL(10,5) NOT NULL`, `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`.
- **Indexes:** `PRIMARY (id)`, `idx_predictions_sample (sample_id)`, `idx_predictions_model (model_name)`.

#### `standards_evaluations` (Legacy — 0 rows)
- **Columns:** `id INT PK AI`, `sample_id INT NOT NULL`, `standard_name VARCHAR(50) NOT NULL`, `overall_status VARCHAR(20) NOT NULL`, `violations_count INT DEFAULT 0`, `details_json LONGTEXT NULL`, `evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`.
- **Indexes:** `PRIMARY (id)`, `idx_standards_sample (sample_id)`, `idx_standards_name (standard_name)`.

### 2.3 Current Backend Database Infrastructure Findings
- `backend/app/database/connection.py` uses `mysql-connector-python` `MySQLConnectionPool` (`autocommit=False`) with a `get_db_connection()` context manager that commits on clean exit and rolls back on exception.
- `backend/app/database/initializer.py` executes on startup via `create_app(..., init_db=True)` and only runs `CREATE TABLE IF NOT EXISTS` for `prediction_history`. It has **no** schema migration tracking table (`schema_migrations`) and cannot apply idempotent `ALTER TABLE` statements.
- `backend/database/` is a duplicate package with no observed imports in `backend/app/`, but per confirmed decision it is **preserved untouched** during Phase 2 until a separate cleanup review verifies all references (including `backend/tests/test_database.py`).

---

## 3. Existing Schema and Relationship Analysis

| Existing Table | Evaluation | Architectural Decision | Rationale & Compatibility Risks |
|---|---|---|---|
| `prediction_history` (44 rows) | Flat, single-table legacy prediction log; lacks user ownership, sample linkage, threshold/scoring-mode metadata, and standards evaluation. | **RETAIN UNTOUCHED (Admin-Only Legacy Read)** | Preserving all 44 rows untouched guarantees zero data loss and preserves legacy test compatibility. Because rows have no reliable user ownership, `/api/history` and `/api/history/<id>` are **administrator-only** in the redesigned app. |
| `users` (0 rows) | Already defines `username`, `email`, `password_hash`, `full_name`, `role`, `is_active`, `created_at`, `updated_at`, and is referenced by `water_samples.fk_samples_user`. | **RETAIN & SAFELY EXTEND (Additive Columns Only)** | Preserves `fk_samples_user` and existing indexes (`idx_users_email` kept untouched). Retains `'user'` in `ENUM('user','assessor','admin')` so no legacy row is ever silently converted, while enforcing `admin`/`assessor` at the application layer. Adds `auth_version`, `last_login_at`, `password_changed_at`, and `created_by_user_id`. |
| `water_samples` (4 rows) | Already has `sample_code`, `user_id`, `location_name`, `source_type`, all 9 canonical parameters, `notes`, and `created_at`, and is referenced by legacy `predictions` (`ON DELETE CASCADE`) and `standards_evaluations` (`ON DELETE CASCADE`). | **RETAIN & SAFELY EXTEND (Additive Columns Only)** | Preserves the 4 existing rows, their `DECIMAL` parameter columns, existing indexes (`idx_samples_code` kept untouched), and child `predictions` (12 rows). Adds `sample_name`, `collection_date`, `is_archived`, `archived_at`, `updated_by_user_id`, and `updated_at`. |
| `predictions` (12 rows) | Tied directly to `water_samples(id)` with `ON DELETE CASCADE`; lacks `assessment_id`, `threshold_applied`, `scoring_mode`, `hard_vote_proportion`, `calibration_status`, and `model_release_version`. | **RETAIN UNTOUCHED (Legacy Archive Table)** | Do NOT drop, alter, or migrate its 12 rows. New ML outputs belong in `assessment_model_results` linked to `assessments`. |
| `standards_evaluations` (0 rows) | Tied directly to `water_samples(id)` with `ON DELETE CASCADE`; lacks `assessment_id`, `standard_version_id`, and immutable versioned rule metadata. | **RETAIN UNTOUCHED (Legacy Archive Table)** | Do NOT drop or alter. New standards evaluations belong in `assessment_standards_evaluations` linked to `assessments` and `water_quality_standard_versions`. |

### Structural Risk in Existing Foreign Keys
Legacy `predictions` and `standards_evaluations` define `ON DELETE CASCADE` pointing to `water_samples(id)`. Hard-deleting any `water_samples` row would permanently destroy legacy `predictions` rows. Therefore:
- Application delete endpoints **only soft-archive** `water_samples` (`is_archived = 1`, `archived_at = NOW()`).
- The new `assessments.sample_id` FK uses **`ON DELETE RESTRICT`** (never `ON DELETE CASCADE` and never `ON DELETE SET NULL`), which both protects registered samples from accidental hard deletion and keeps the strict `source_mode`/`sample_id` `CHECK` constraint unconditionally valid.

---

## 4. Proposed Entity Descriptions

### 4.1 Extended Existing Entities

1. **`users` (Extended Legacy Table)**  
   Stores authenticated application accounts (`admin`, `assessor`, plus legacy `'user'` preserved in the column ENUM for backward compatibility). Adds `auth_version` (`INT UNSIGNED NOT NULL DEFAULT 1`, incremented on password change, deactivation, or role change to immediately invalidate previously issued Flask signed session cookies), `last_login_at`, `password_changed_at`, and `created_by_user_id`.

2. **`water_samples` (Extended Legacy Table)**  
   Registry of physical or field water samples. Holds mutable sample metadata (`sample_code`, `sample_name`, `location_name`, `source_type`, `collection_date`, `notes`, `is_archived`, `archived_at`) and the latest recorded nine physicochemical measurements. Editing a sample's values updates `water_samples` for future assessments **without** altering any historical assessment snapshot. Assessors may only view and manage samples where `user_id = current_user.id`; administrators may access all samples (including legacy unowned samples where `user_id IS NULL`).

### 4.2 New Core Entities

3. **`assessments`**  
   The permanently retained, immutable parent record for every water quality assessment run (`source_mode = 'registered_sample'` with non-null `sample_id`, or `source_mode = 'manual'` with `sample_id IS NULL`). Stores a unique human-readable `assessment_code` (e.g., `ASM-20261129-0001`), `created_by_user_id`, `execution_mode` (`single_model` or `comparative`), `primary_model_key` (default `svm`), exact artifact provenance (`model_release_version`, `model_manifest_version`, `model_manifest_sha256`, `preprocessing_version`, `preprocessing_sha256`), `primary_predicted_class`, `primary_predicted_label`, `standards_summary_status`, `notes`, and `created_at`.

4. **`assessment_parameter_snapshots`**  
   Strictly 1-to-1 immutable snapshot (`UNIQUE(assessment_id)`) of the nine physicochemical inputs at the exact moment the assessment was executed. Stores:
   - Raw submitted values as **`DOUBLE NULL`** (IEEE-754 64-bit float) for exact fidelity with Python `float` and NumPy `float64` used by `ModelService` and `models/final/preprocessing.json`.
   - `missing_count`, `imputed_fields_json` (which features were `NULL` and the exact training-set mean applied from `preprocessing.json`), and `effective_parameters_json` (the exact 9-element post-imputation vector before standard scaling).
   - Captured sample context (`sample_code_snapshot`, `location_name_snapshot`, `source_type_snapshot`).

5. **`assessment_model_results`**  
   1-to-Many child of `assessments` (1 row for `single_model`, 3 rows for `comparative`). Stores exact model identity (`model_key`, `candidate_id`, `model_role`, `model_release_version`, `model_artifact_sha256`), binary classification (`predicted_class`, `predicted_label`), primary continuous score in full `DOUBLE` precision (`score_type`, `score_value`, `calibration_status`), applied decision threshold in `DOUBLE` (`threshold_applied`), scoring mode (`scoring_mode`), optional secondary RF hard-vote outputs in `DOUBLE` (`secondary_score_type`, `secondary_score_value`, `secondary_predicted_class`), and `is_primary_model`.

6. **`water_quality_standard_versions`**  
   Immutable version header for regulatory drinking-water frameworks (e.g., `NDWQS_2079` v`2079.1`, `WHO_GDWQ_4ED` v`4.0`). Controls activation (`is_active`) and publication lock (`published_at`). Once published or referenced by any assessment, its child rules cannot be edited in place; any limit change requires creating a new version.

7. **`water_quality_standard_rules`**  
   1-to-Many child of `water_quality_standard_versions` defining the nine physicochemical parameter rules (`parameter_key`, `display_name`, `unit`, `min_value`, `max_value`, `comparison_mode`, `is_directly_comparable`, `scientific_note`) for a specific immutable standard version.

8. **`assessment_standards_evaluations`**  
   1-to-Many child of `assessments` referencing `water_quality_standard_versions(id)` (`ON DELETE RESTRICT`). Stores denormalized `standard_code`, `standard_version`, `standard_name`, `overall_status`, parameter counts (`evaluated_parameters_count`, `compliant_count`, `violation_count`, `missing_count`, `informational_count`), and an immutable `parameter_results_json` snapshot of every parameter's raw value, applied limit, status, and caveat at evaluation time.

9. **`activity_logs`**  
   Append-only audit trail recording security and domain events (`auth.login_success`, `auth.login_failed`, `auth.logout`, `auth.password_changed`, `user.created`, `user.updated`, `user.password_reset`, `sample.created`, `sample.updated`, `sample.archived`, `assessment.created`, `assessment.notes_updated`, `standard_version.created`, `standard_version.status_updated`, `settings.updated`, `report.exported`).

10. **`system_settings`**  
    Key-value table for non-secret operational configuration (`default_assessment_mode`, `default_standard_codes`, `allow_legacy_predict_endpoint`, `session_idle_timeout_minutes`, `organization_name`). Never stores credentials, `SECRET_KEY`, or ML thresholds/hyperparameters.

11. **`schema_migrations`**  
    Durably tracks Phase 2+ migration lifecycle states (`version`, `name`, `checksum`, `status`, `started_at`, `applied_at`, `updated_at`, `error_message`, `details_json`) across `in_progress`, `applied`, `failed`, `rollback_blocked`, and `rollback_partial` states so incomplete DDL runs and blocked rollbacks are always recorded and reconcilable against `INFORMATION_SCHEMA`.

### 4.3 Untouched Legacy Tables (Retained for Preservation)
- `prediction_history` (44 rows)
- `predictions` (12 rows)
- `standards_evaluations` (0 rows)

---

## 5. Proposed ER Diagram

```mermaid
erDiagram
    users ||--o{ water_samples : "owns / updates"
    users ||--o{ assessments : "executes"
    users ||--o{ water_quality_standard_versions : "publishes"
    users ||--o{ activity_logs : "performs"
    users ||--o{ system_settings : "updates"
    users ||--o{ users : "created_by"

    water_samples ||--o{ assessments : "optional_source (RESTRICT)"
    assessments ||--|| assessment_parameter_snapshots : "has_immutable_snapshot (RESTRICT)"
    assessments ||--|{ assessment_model_results : "has_model_outputs (RESTRICT)"
    assessments ||--o{ assessment_standards_evaluations : "has_standards_checks (RESTRICT)"

    water_quality_standard_versions ||--|{ water_quality_standard_rules : "defines_immutable_rules"
    water_quality_standard_versions ||--o{ assessment_standards_evaluations : "evaluated_against (RESTRICT)"

    water_samples ||--o{ predictions : "LEGACY_UNTOUCHED (CASCADE)"
    water_samples ||--o{ standards_evaluations : "LEGACY_UNTOUCHED (CASCADE)"

    users {
        INT id PK
        VARCHAR username UK
        VARCHAR email UK
        VARCHAR password_hash
        VARCHAR full_name
        ENUM role "user|assessor|admin"
        TINYINT is_active
        INT auth_version "invalidates signed cookies"
        TIMESTAMP last_login_at
        TIMESTAMP password_changed_at
        INT created_by_user_id FK
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    water_samples {
        INT id PK
        VARCHAR sample_code UK
        INT user_id FK
        VARCHAR sample_name
        VARCHAR location_name
        VARCHAR source_type
        DATE collection_date
        DECIMAL ph
        DECIMAL hardness
        DECIMAL solids
        DECIMAL chloramines
        DECIMAL sulfate
        DECIMAL conductivity
        DECIMAL organic_carbon
        DECIMAL trihalomethanes
        DECIMAL turbidity
        TEXT notes
        TINYINT is_archived
        TIMESTAMP archived_at
        INT updated_by_user_id FK
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    assessments {
        BIGINT id PK
        VARCHAR assessment_code UK
        INT sample_id FK "NULL iff manual"
        INT created_by_user_id FK
        ENUM source_mode "registered_sample|manual"
        ENUM execution_mode "single_model|comparative"
        VARCHAR primary_model_key
        VARCHAR model_release_version
        VARCHAR model_manifest_version
        CHAR model_manifest_sha256 "SHA-256 of manifest.json"
        VARCHAR preprocessing_version
        CHAR preprocessing_sha256 "SHA-256 of preprocessing.json"
        TINYINT primary_predicted_class
        VARCHAR primary_predicted_label
        VARCHAR standards_summary_status
        TEXT notes
        TIMESTAMP created_at
    }

    assessment_parameter_snapshots {
        BIGINT id PK
        BIGINT assessment_id FK "UK"
        VARCHAR sample_code_snapshot
        VARCHAR location_name_snapshot
        VARCHAR source_type_snapshot
        DOUBLE ph
        DOUBLE hardness
        DOUBLE solids
        DOUBLE chloramines
        DOUBLE sulfate
        DOUBLE conductivity
        DOUBLE organic_carbon
        DOUBLE trihalomethanes
        DOUBLE turbidity
        TINYINT missing_count
        LONGTEXT imputed_fields_json
        LONGTEXT effective_parameters_json
        TIMESTAMP captured_at
    }

    assessment_model_results {
        BIGINT id PK
        BIGINT assessment_id FK
        VARCHAR model_key
        VARCHAR candidate_id
        VARCHAR model_role
        VARCHAR model_release_version
        CHAR model_artifact_sha256 "SHA-256 of model JSON"
        TINYINT is_primary_model
        TINYINT predicted_class
        VARCHAR predicted_label
        VARCHAR score_type
        DOUBLE score_value
        DOUBLE threshold_applied
        VARCHAR scoring_mode
        VARCHAR calibration_status
        VARCHAR secondary_score_type
        DOUBLE secondary_score_value
        TINYINT secondary_predicted_class
        TIMESTAMP created_at
    }

    water_quality_standard_versions {
        INT id PK
        VARCHAR standard_code
        VARCHAR standard_version
        VARCHAR standard_name
        TINYINT is_active
        TIMESTAMP published_at
        TEXT release_notes
        INT created_by_user_id FK
        TIMESTAMP created_at
    }

    water_quality_standard_rules {
        INT id PK
        INT standard_version_id FK
        VARCHAR parameter_key
        VARCHAR display_name
        VARCHAR unit
        DECIMAL min_value
        DECIMAL max_value
        ENUM comparison_mode "range|max_only|min_only|informational_only"
        TINYINT is_directly_comparable
        TEXT scientific_note
    }

    assessment_standards_evaluations {
        BIGINT id PK
        BIGINT assessment_id FK
        INT standard_version_id FK
        VARCHAR standard_code
        VARCHAR standard_version
        VARCHAR standard_name
        ENUM overall_status "compliant|non_compliant|partially_evaluable|not_evaluable"
        TINYINT evaluated_parameters_count
        TINYINT compliant_count
        TINYINT violation_count
        TINYINT missing_count
        TINYINT informational_count
        LONGTEXT parameter_results_json
        TIMESTAMP evaluated_at
    }

    activity_logs {
        BIGINT id PK
        INT actor_user_id FK
        VARCHAR actor_role
        VARCHAR action
        VARCHAR entity_type
        VARCHAR entity_id
        ENUM status "success|failure"
        LONGTEXT details_json
        VARCHAR ip_address
        VARCHAR user_agent
        TIMESTAMP created_at
    }

    system_settings {
        VARCHAR setting_key PK
        TEXT setting_value
        ENUM value_type "string|integer|boolean|json"
        VARCHAR description
        TINYINT is_public
        INT updated_by_user_id FK
        TIMESTAMP updated_at
    }
```

---

## 6. Proposed Database Schema (SQL DDL Specification)

> **PROPOSAL ONLY — DO NOT EXECUTE IN PHASE 2 DESIGN.**  
> All statements below target MariaDB `10.4.32` (`InnoDB`, `utf8mb4`, `utf8mb4_unicode_ci`). Explicit `LONGTEXT` with `CHECK (JSON_VALID(...))` is used for JSON columns. MariaDB `10.4.32` enforces `CHECK` constraints (introduced in MariaDB 10.2.1).

### 6.1 Stage M1: Migration Tracking Table (`001_schema_migrations.sql`)

```sql
CREATE TABLE IF NOT EXISTS `schema_migrations` (
  `version` VARCHAR(32) NOT NULL,
  `name` VARCHAR(150) NOT NULL,
  `checksum` CHAR(64) NOT NULL,
  `status` ENUM(
    'in_progress',
    'applied',
    'failed',
    'rollback_blocked',
    'rollback_partial'
  ) NOT NULL DEFAULT 'in_progress',
  `started_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `applied_at` TIMESTAMP NULL DEFAULT NULL,
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  `error_message` TEXT NULL DEFAULT NULL,
  `details_json` LONGTEXT NULL DEFAULT NULL,
  PRIMARY KEY (`version`),
  CONSTRAINT `chk_migrations_details_json` CHECK (`details_json` IS NULL OR JSON_VALID(`details_json`))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

### 6.2 Stage M2: Safe Additive Extensions to Existing Tables (`002_extend_users_and_samples.sql`)

```sql
-- 1. Extend existing `users` table (preserves ENUM('user','assessor','admin') and all existing indexes)
ALTER TABLE `users`
  ADD COLUMN IF NOT EXISTS `auth_version` INT UNSIGNED NOT NULL DEFAULT 1 AFTER `is_active`,
  ADD COLUMN IF NOT EXISTS `last_login_at` TIMESTAMP NULL DEFAULT NULL AFTER `auth_version`,
  ADD COLUMN IF NOT EXISTS `password_changed_at` TIMESTAMP NULL DEFAULT NULL AFTER `last_login_at`,
  ADD COLUMN IF NOT EXISTS `created_by_user_id` INT NULL DEFAULT NULL AFTER `password_changed_at`,
  ADD INDEX IF NOT EXISTS `idx_users_is_active` (`is_active`),
  ADD INDEX IF NOT EXISTS `idx_users_created_by` (`created_by_user_id`);

-- Executed by migration runner ONLY if fk_users_created_by does not exist in INFORMATION_SCHEMA.TABLE_CONSTRAINTS
ALTER TABLE `users`
  ADD CONSTRAINT `fk_users_created_by`
  FOREIGN KEY (`created_by_user_id`) REFERENCES `users`(`id`)
  ON DELETE SET NULL ON UPDATE CASCADE;

-- 2. Extend existing `water_samples` table (preserves all 4 existing rows, DECIMAL columns, and legacy indexes/FKs)
ALTER TABLE `water_samples`
  ADD COLUMN IF NOT EXISTS `sample_name` VARCHAR(150) NULL DEFAULT NULL AFTER `sample_code`,
  ADD COLUMN IF NOT EXISTS `collection_date` DATE NULL DEFAULT NULL AFTER `source_type`,
  ADD COLUMN IF NOT EXISTS `is_archived` TINYINT(1) NOT NULL DEFAULT 0 AFTER `notes`,
  ADD COLUMN IF NOT EXISTS `archived_at` TIMESTAMP NULL DEFAULT NULL AFTER `is_archived`,
  ADD COLUMN IF NOT EXISTS `updated_by_user_id` INT NULL DEFAULT NULL AFTER `archived_at`,
  ADD COLUMN IF NOT EXISTS `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP AFTER `created_at`,
  ADD INDEX IF NOT EXISTS `idx_samples_user_archived` (`user_id`, `is_archived`),
  ADD INDEX IF NOT EXISTS `idx_samples_collection_date` (`collection_date`),
  ADD INDEX IF NOT EXISTS `idx_samples_updated_by` (`updated_by_user_id`);

-- Executed by migration runner ONLY if fk_samples_updated_by does not exist in INFORMATION_SCHEMA.TABLE_CONSTRAINTS
ALTER TABLE `water_samples`
  ADD CONSTRAINT `fk_samples_updated_by`
  FOREIGN KEY (`updated_by_user_id`) REFERENCES `users`(`id`)
  ON DELETE SET NULL ON UPDATE CASCADE;
```

### 6.3 Stage M3: New Core Assessment, Standards, Audit & Settings Tables (`003_create_core_tables.sql`)

```sql
-- 3. Parent Assessments table (permanently retained; no application delete endpoint)
CREATE TABLE IF NOT EXISTS `assessments` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_code` VARCHAR(40) NOT NULL,
  `sample_id` INT NULL DEFAULT NULL,
  `created_by_user_id` INT NOT NULL,
  `source_mode` ENUM('registered_sample', 'manual') NOT NULL,
  `execution_mode` ENUM('single_model', 'comparative') NOT NULL DEFAULT 'comparative',
  `primary_model_key` VARCHAR(40) NOT NULL DEFAULT 'svm',
  `model_release_version` VARCHAR(40) NOT NULL,
  `model_manifest_version` VARCHAR(20) NOT NULL DEFAULT '1.0.0',
  `model_manifest_sha256` CHAR(64) NOT NULL,
  `preprocessing_version` VARCHAR(20) NOT NULL DEFAULT '1.0.0',
  `preprocessing_sha256` CHAR(64) NOT NULL,
  `primary_predicted_class` TINYINT NOT NULL,
  `primary_predicted_label` VARCHAR(20) NOT NULL,
  `standards_summary_status` VARCHAR(30) NOT NULL DEFAULT 'not_evaluable',
  `notes` TEXT NULL DEFAULT NULL,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY `uq_assessments_code` (`assessment_code`),
  INDEX `idx_assessments_sample_id` (`sample_id`),
  INDEX `idx_assessments_created_by` (`created_by_user_id`),
  INDEX `idx_assessments_created_at` (`created_at`),
  INDEX `idx_assessments_primary_class` (`primary_predicted_class`),
  INDEX `idx_assessments_standards_status` (`standards_summary_status`),
  INDEX `idx_assessments_user_created` (`created_by_user_id`, `created_at`),
  INDEX `idx_assessments_manifest_sha` (`model_manifest_sha256`),

  CONSTRAINT `chk_assessments_primary_class` CHECK (`primary_predicted_class` IN (0, 1)),
  CONSTRAINT `chk_assessments_source_sample` CHECK (
    (`source_mode` = 'manual' AND `sample_id` IS NULL) OR
    (`source_mode` = 'registered_sample' AND `sample_id` IS NOT NULL)
  ),
  CONSTRAINT `fk_assessments_sample`
    FOREIGN KEY (`sample_id`) REFERENCES `water_samples`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT `fk_assessments_created_by`
    FOREIGN KEY (`created_by_user_id`) REFERENCES `users`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 4. Immutable Full-Precision Parameter Snapshots (strictly 1-to-1 with assessments)
CREATE TABLE IF NOT EXISTS `assessment_parameter_snapshots` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_id` BIGINT NOT NULL,
  `sample_code_snapshot` VARCHAR(50) NULL DEFAULT NULL,
  `location_name_snapshot` VARCHAR(150) NULL DEFAULT NULL,
  `source_type_snapshot` VARCHAR(50) NULL DEFAULT NULL,

  -- Raw submitted physicochemical parameters in IEEE-754 DOUBLE (float64)
  -- Preserves full floating-point fidelity to reproduce preprocessing & inference exactly
  `ph` DOUBLE NULL DEFAULT NULL,
  `hardness` DOUBLE NULL DEFAULT NULL,
  `solids` DOUBLE NULL DEFAULT NULL,
  `chloramines` DOUBLE NULL DEFAULT NULL,
  `sulfate` DOUBLE NULL DEFAULT NULL,
  `conductivity` DOUBLE NULL DEFAULT NULL,
  `organic_carbon` DOUBLE NULL DEFAULT NULL,
  `trihalomethanes` DOUBLE NULL DEFAULT NULL,
  `turbidity` DOUBLE NULL DEFAULT NULL,

  -- Imputation & preprocessing transparency metadata
  `missing_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `imputed_fields_json` LONGTEXT NOT NULL,
  `effective_parameters_json` LONGTEXT NOT NULL,
  `captured_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY `uq_snapshot_assessment` (`assessment_id`),
  CONSTRAINT `chk_snapshot_missing_count` CHECK (`missing_count` <= 9),
  CONSTRAINT `chk_snapshot_imputed_json` CHECK (JSON_VALID(`imputed_fields_json`)),
  CONSTRAINT `chk_snapshot_effective_json` CHECK (JSON_VALID(`effective_parameters_json`)),
  CONSTRAINT `fk_snapshot_assessment`
    FOREIGN KEY (`assessment_id`) REFERENCES `assessments`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 5. Per-Model ML Results (1 row for single_model, 3 rows for comparative)
CREATE TABLE IF NOT EXISTS `assessment_model_results` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_id` BIGINT NOT NULL,
  `model_key` ENUM('logistic_regression', 'svm', 'random_forest') NOT NULL,
  `candidate_id` VARCHAR(40) NOT NULL,
  `model_role` VARCHAR(30) NOT NULL,
  `model_release_version` VARCHAR(40) NOT NULL,
  `model_artifact_sha256` CHAR(64) NOT NULL,
  `is_primary_model` TINYINT(1) NOT NULL DEFAULT 0,

  -- Classification output
  `predicted_class` TINYINT NOT NULL,
  `predicted_label` VARCHAR(20) NOT NULL,

  -- Primary continuous score & exact interpretation metadata (IEEE-754 DOUBLE for full precision)
  `score_type` VARCHAR(60) NOT NULL,
  `score_value` DOUBLE NOT NULL,
  `threshold_applied` DOUBLE NOT NULL,
  `scoring_mode` VARCHAR(40) NOT NULL,
  `calibration_status` VARCHAR(40) NOT NULL,

  -- Optional secondary score (e.g., Random Forest hard-vote proportion from identical trees)
  `secondary_score_type` VARCHAR(60) NULL DEFAULT NULL,
  `secondary_score_value` DOUBLE NULL DEFAULT NULL,
  `secondary_predicted_class` TINYINT NULL DEFAULT NULL,

  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY `uq_model_result_assessment_model` (`assessment_id`, `model_key`),
  INDEX `idx_model_results_model_key` (`model_key`),
  INDEX `idx_model_results_predicted_class` (`model_key`, `predicted_class`),

  CONSTRAINT `chk_model_pred_class` CHECK (`predicted_class` IN (0, 1)),
  CONSTRAINT `chk_model_sec_pred_class` CHECK (`secondary_predicted_class` IS NULL OR `secondary_predicted_class` IN (0, 1)),
  CONSTRAINT `fk_model_results_assessment`
    FOREIGN KEY (`assessment_id`) REFERENCES `assessments`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 6a. Immutable Water Quality Standard Versions (header)
CREATE TABLE IF NOT EXISTS `water_quality_standard_versions` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `standard_code` VARCHAR(32) NOT NULL,
  `standard_version` VARCHAR(32) NOT NULL,
  `standard_name` VARCHAR(120) NOT NULL,
  `is_active` TINYINT(1) NOT NULL DEFAULT 0,
  `published_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `release_notes` TEXT NULL DEFAULT NULL,
  `created_by_user_id` INT NULL DEFAULT NULL,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY `uq_std_code_version` (`standard_code`, `standard_version`),
  INDEX `idx_std_versions_active` (`standard_code`, `is_active`),
  CONSTRAINT `fk_std_versions_created_by`
    FOREIGN KEY (`created_by_user_id`) REFERENCES `users`(`id`)
    ON DELETE SET NULL ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 6b. Immutable Water Quality Standard Rules (per-parameter definitions for a version)
CREATE TABLE IF NOT EXISTS `water_quality_standard_rules` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `standard_version_id` INT NOT NULL,
  `parameter_key` VARCHAR(40) NOT NULL,
  `display_name` VARCHAR(100) NOT NULL,
  `unit` VARCHAR(40) NOT NULL,
  `min_value` DECIMAL(12, 4) NULL DEFAULT NULL,
  `max_value` DECIMAL(12, 4) NULL DEFAULT NULL,
  `comparison_mode` ENUM('range', 'max_only', 'min_only', 'informational_only') NOT NULL,
  `is_directly_comparable` TINYINT(1) NOT NULL DEFAULT 1,
  `scientific_note` TEXT NULL DEFAULT NULL,

  UNIQUE KEY `uq_std_rule_version_param` (`standard_version_id`, `parameter_key`),
  CONSTRAINT `chk_std_rules_minmax` CHECK (`min_value` IS NULL OR `max_value` IS NULL OR `min_value` <= `max_value`),
  CONSTRAINT `chk_std_rules_mode_consistency` CHECK (
    (`comparison_mode` = 'informational_only' AND `is_directly_comparable` = 0) OR
    (`comparison_mode` = 'range' AND `min_value` IS NOT NULL AND `max_value` IS NOT NULL) OR
    (`comparison_mode` = 'max_only' AND `max_value` IS NOT NULL) OR
    (`comparison_mode` = 'min_only' AND `min_value` IS NOT NULL)
  ),
  CONSTRAINT `fk_std_rules_version`
    FOREIGN KEY (`standard_version_id`) REFERENCES `water_quality_standard_versions`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 7. Immutable Assessment Standards Evaluations
CREATE TABLE IF NOT EXISTS `assessment_standards_evaluations` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_id` BIGINT NOT NULL,
  `standard_version_id` INT NOT NULL,
  `standard_code` VARCHAR(32) NOT NULL,
  `standard_version` VARCHAR(32) NOT NULL,
  `standard_name` VARCHAR(120) NOT NULL,
  `overall_status` ENUM('compliant', 'non_compliant', 'partially_evaluable', 'not_evaluable') NOT NULL,
  `evaluated_parameters_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `compliant_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `violation_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `missing_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `informational_count` TINYINT UNSIGNED NOT NULL DEFAULT 0,
  `parameter_results_json` LONGTEXT NOT NULL,
  `evaluated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY `uq_eval_assessment_standard` (`assessment_id`, `standard_code`),
  INDEX `idx_eval_standard_version` (`standard_version_id`),
  INDEX `idx_eval_standard_status` (`standard_code`, `overall_status`),
  CONSTRAINT `chk_eval_results_json` CHECK (JSON_VALID(`parameter_results_json`)),
  CONSTRAINT `fk_eval_assessment`
    FOREIGN KEY (`assessment_id`) REFERENCES `assessments`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT `fk_eval_standard_version`
    FOREIGN KEY (`standard_version_id`) REFERENCES `water_quality_standard_versions`(`id`)
    ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 8. Append-Only Activity / Audit Logs
CREATE TABLE IF NOT EXISTS `activity_logs` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `actor_user_id` INT NULL DEFAULT NULL,
  `actor_role` VARCHAR(20) NULL DEFAULT NULL,
  `action` VARCHAR(80) NOT NULL,
  `entity_type` VARCHAR(40) NOT NULL,
  `entity_id` VARCHAR(64) NULL DEFAULT NULL,
  `status` ENUM('success', 'failure') NOT NULL DEFAULT 'success',
  `details_json` LONGTEXT NULL DEFAULT NULL,
  `ip_address` VARCHAR(45) NULL DEFAULT NULL,
  `user_agent` VARCHAR(255) NULL DEFAULT NULL,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  INDEX `idx_activity_actor` (`actor_user_id`, `created_at`),
  INDEX `idx_activity_action` (`action`, `created_at`),
  INDEX `idx_activity_entity` (`entity_type`, `entity_id`),
  INDEX `idx_activity_created` (`created_at`),
  CONSTRAINT `chk_activity_details_json` CHECK (`details_json` IS NULL OR JSON_VALID(`details_json`)),
  CONSTRAINT `fk_activity_actor`
    FOREIGN KEY (`actor_user_id`) REFERENCES `users`(`id`)
    ON DELETE SET NULL ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 9. Application System Settings (Non-Secret Operational Config Only)
CREATE TABLE IF NOT EXISTS `system_settings` (
  `setting_key` VARCHAR(80) NOT NULL,
  `setting_value` TEXT NOT NULL,
  `value_type` ENUM('string', 'integer', 'boolean', 'json') NOT NULL DEFAULT 'string',
  `description` VARCHAR(255) NULL DEFAULT NULL,
  `is_public` TINYINT(1) NOT NULL DEFAULT 0,
  `updated_by_user_id` INT NULL DEFAULT NULL,
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

  PRIMARY KEY (`setting_key`),
  CONSTRAINT `fk_settings_updated_by`
    FOREIGN KEY (`updated_by_user_id`) REFERENCES `users`(`id`)
    ON DELETE SET NULL ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

---

## 7. Explanation of Immutable Assessment Snapshot Design & Preprocessing Traceability

In water quality management, a registered water sample (`water_samples`) represents a field record whose metadata or measurements may later be corrected, re-tested, or soft-archived. Joining historical assessments directly against mutable `water_samples` columns would silently falsify past ML predictions and compliance reports.

### 7.1 Snapshot-at-Execution Guarantee
When `POST /api/assessments` executes:
1. If `source_mode = 'registered_sample'`, the backend loads the authorized `water_samples` row (`sample_id` must be non-null and not archived) and copies its nine parameter values and context (`sample_code`, `location_name`, `source_type`) into `assessment_parameter_snapshots`.
2. If `source_mode = 'manual'`, `sample_id` is strictly `NULL` (enforced by `chk_assessments_source_sample`) and the submitted nine parameter values plus optional `sample_context` are written to `assessment_parameter_snapshots`.
3. No `PUT` or `PATCH` endpoint exists for `assessment_parameter_snapshots`, `assessment_model_results`, or `assessment_standards_evaluations`. Only `assessments.notes` may be updated via `PATCH /api/assessments/<id>/notes`.

### 7.2 Precision Preservation & Relationship to `models/final/preprocessing.json`
The production preprocessing artifact (`models/final/preprocessing.json`, `serialization_version = "1.0.0"`) defines a two-stage pipeline fitted exclusively on the `2,620` outer-training records:

1. **Raw Submitted Vector ($x_{\text{raw}}$):**  
   Nine canonical features in exact casing (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`), where omitted inputs are `NULL`.
   - Stored in `assessment_parameter_snapshots` using **`DOUBLE NULL`** (IEEE-754 64-bit float) rather than fixed 4-decimal `DECIMAL` columns so inputs with arbitrary floating-point precision (e.g., `7.095017165173512`) are preserved without rounding loss.
   - *(Legacy `water_samples` keeps its existing `DECIMAL` columns untouched for non-destructive compatibility; when an assessment runs from a registered sample, those exact `Decimal` values are converted to Python `float` and stored identically in `assessment_parameter_snapshots`.)*
2. **Missing Values & Mean Imputation ($x_{\text{eff}}$):**  
   `preprocessing.json` specifies `imputation.strategy = "mean"` with full `float64` training means (e.g., `ph = 7.095017165173512`, `Hardness = 196.69839984736467`, `Solids = 22006.044586928205`, etc.).
   - `missing_count` records how many of the 9 raw inputs were `NULL`.
   - `imputed_fields_json` records the exact map of `{ "<feature_name>": <training_mean_applied> }` for every `NULL` input.
   - `effective_parameters_json` records the complete 9-feature post-imputation `float64` dictionary actually passed into standard scaling.
3. **Standard Scaling & Inference ($x_{\text{scaled}}$):**  
   `ModelService` computes $z_j = (x_{\text{eff}, j} - \mu_j) / \sigma_j$ using `preprocessing.json` (`scaling.means` and `scaling.scales`) in memory without modifying existing preprocessing or model math.

### 7.3 Cryptographic Artifact Reproducibility & Drift Detection
Version strings alone (`model_release_version = "2.0.0-stage6"`, `preprocessing_version = "1.0.0"`) cannot detect silent file replacement if an artifact in `models/final/` is overwritten without bumping its version label. To guarantee strict reproducibility without altering existing production artifacts:

1. **Startup Read-Only Checksum Computation:** When `ModelService.initialize()` loads `models/final/`, it computes and caches the hex SHA-256 digests (via Python's standard `hashlib.sha256`) of:
   - `manifest.json` → persisted on `assessments.model_manifest_sha256` alongside `model_manifest_version` (`1.0.0`) and `model_release_version` (`2.0.0-stage6`).
   - `preprocessing.json` → persisted on `assessments.preprocessing_sha256` alongside `preprocessing_version` (`1.0.0`).
   - Each model artifact (`logistic_regression.json`, `svm.json`, `random_forest.json`) → persisted on `assessment_model_results.model_artifact_sha256`.
2. **Historical Resolution:** Any historical assessment resolves unambiguously to the exact release and artifact binaries via `(model_release_version, model_manifest_version, model_manifest_sha256, preprocessing_version, preprocessing_sha256)` and per-model `model_artifact_sha256`.
3. **Preventing Silent Reproducibility Drift:** If an artifact in `models/final/` is ever replaced without updating version metadata, its runtime SHA-256 immediately diverges from prior `assessments` rows, making drift detectable in `GET /api/admin/system-status` and audits. Future model promotions must archive the superseded release directory (e.g., `models/archive/<model_release_version>/`) rather than overwriting historical files without a backup.

### 7.4 Immutability Enforcement & Permanent Assessment Retention Policy

**Permanent Retention Policy:**  
Historical assessments are retained permanently through normal application operations. **No `DELETE /api/assessments/<id>` endpoint is provided.** Parameter snapshots, model results, and standards evaluations remain permanently bound to their parent assessment; only `assessments.notes` may be updated via `PATCH /api/assessments/<id>/notes`.

**Application-Level vs. Database-Level Immutability:**

| Layer | Enforcement Mechanism | Scope |
|---|---|---|
| **Application-Level (Mandatory)** | **Repository & Service Boundaries:** `assessment_repository.py` exposes **no** `update` or `delete` methods for `assessment_parameter_snapshots`, `assessment_model_results`, or `assessment_standards_evaluations`, and exposes **only** `update_notes(assessment_id, notes)` on `assessments`. `standard_repository.py` exposes **no** `update` or `delete` methods for `water_quality_standard_rules` and **only** `set_version_active_status(version_id, is_active)` on `water_quality_standard_versions`. | Enforces immutability across all API routes (`405`/`409` on any unauthorized mutation) and internal services. |
| **Automated Test Verification (Mandatory)** | Phase 2 test suite must verify: (1) no `DELETE /api/assessments/<id>` or rule-mutation route exists (`405`/`409`), (2) editing a `water_samples` record leaves prior `assessment_parameter_snapshots` byte-for-byte unchanged, (3) publishing/activating a new standard version leaves prior `assessment_standards_evaluations` unchanged, and (4) `PATCH /api/assessments/<id>/notes` modifies only `notes` and logs an audit entry. | Prevents regressions during future development. |
| **Database-Level (Pragmatic)** | **`ON DELETE RESTRICT` Foreign Keys:** `fk_snapshot_assessment`, `fk_model_results_assessment`, `fk_eval_assessment`, `fk_assessments_sample`, `fk_assessments_created_by`, `fk_std_rules_version`, and `fk_eval_standard_version` all use `ON DELETE RESTRICT`, blocking accidental cascading or parent deletions at the engine level. | Protects referential integrity even against accidental direct SQL `DELETE` statements. |
| **Database-Level Triggers (Evaluated & Deferred)** | MariaDB `BEFORE UPDATE` / `BEFORE DELETE` triggers could block direct DBA `UPDATE` statements on immutable tables, but they add operational friction during legitimate schema maintenance and recovery. In Purity's single-backend Flask architecture, repository/service enforcement + `ON DELETE RESTRICT` + automated tests provide strong protection without unnecessary complexity; triggers remain an optional future hardening migration if ever required. | Avoids over-engineering while keeping a clean upgrade path. |

---

## 8. Model-Result and Standards-Evaluation Storage Design

### 8.1 Scientifically Accurate ML Output Storage (`assessment_model_results`)

Every model in `models/final/` (`model_release_version = "2.0.0-stage6"`) produces mathematically distinct continuous outputs:

| `model_key` | `candidate_id` | `model_role` | `score_type` | `threshold_applied` | `scoring_mode` | `calibration_status` | Secondary Output Stored |
|---|---|---|---|---:|---|---|---|
| `logistic_regression` | `LR-2-Stage6` | `baseline` | `estimated_sigmoid_probability` | `0.500000` | `sigmoid` | `uncalibrated` | `NULL` |
| `svm` | `SVM-3-Stage6` | `primary` | `raw_decision_margin` | `-0.280000` | `raw_margin` | `not_applicable_raw_margin` | `NULL` |
| `random_forest` | `RF-Reg-SoftLeaf-Stage6` | `secondary` | `uncalibrated_soft_leaf_proportion` | `0.470000` | `soft_leaf` | `uncalibrated` | `secondary_score_type = 'hard_vote_proportion'`, `secondary_score_value`, `secondary_predicted_class` |

- `execution_mode = 'single_model'` inserts 1 row (`is_primary_model = 1`).
- `execution_mode = 'comparative'` inserts 3 rows (`is_primary_model = 1` on `svm`).
- `score_value`, `threshold_applied`, and `secondary_score_value` are stored as IEEE-754 **`DOUBLE`** (`float64`), preserving exact floating-point outputs from NumPy/Python without fixed-decimal rounding while keeping all `score_type`, `scoring_mode`, `calibration_status`, and `model_artifact_sha256` metadata intact.
- Persisting `score_type`, `threshold_applied`, `scoring_mode`, and `calibration_status` prevents UI/reports from mislabeling SVM raw margins as probabilities or misrepresenting uncalibrated LR/RF scores.

### 8.2 Immutable Standards Versioning & Verified Comparability Rules

#### Version Immutability & Active Version Selection
1. **Immutability Rule:** Once a `water_quality_standard_versions` record is created/published (or referenced by any `assessment_standards_evaluations` row), **none** of its `water_quality_standard_rules` rows (`min_value`, `max_value`, `comparison_mode`, `unit`, `is_directly_comparable`, `scientific_note`) may be modified in place.
2. **Introducing Changes:** Any limit update must be created as a **new version** (`POST /api/standards/versions`, e.g., `NDWQS_2079` v`2079.2`), cloning or specifying the complete 9-parameter rule set.
3. **Activation Lifecycle:** Administrators may activate or deactivate an existing version (`PATCH /api/standards/versions/<version_id>/status`). Activating version $V$ for `standard_code = C` atomically sets `is_active = 0` on all other versions of `C` and `is_active = 1` on $V$ within a single transaction, guaranteeing at most **one** active version per `standard_code`.
4. **Selection During Assessment Creation:** When `POST /api/assessments` receives `standard_codes` (defaulting to active codes from `system_settings`, e.g., `["NDWQS_2079", "WHO_GDWQ_4ED"]`), `StandardsService` resolves the single active `water_quality_standard_versions` row (`WHERE standard_code = %s AND is_active = 1`), loads its immutable `water_quality_standard_rules`, evaluates the **raw submitted values** (never mean-imputed values), and persists both `standard_version_id` and the complete `parameter_results_json` snapshot.

#### Verified Parameter Comparability Analysis (NDWQS 2079 & WHO GDWQ 4th Ed.)

Each of the nine canonical physicochemical dataset parameters has been verified against Nepal's **NDWQS 2079** and **WHO Guidelines for Drinking-water Quality (4th Ed.)** (cross-checked with `frontend/src/config/waterData.js`):

| `parameter_key` | Dataset Unit / Definition | `NDWQS_2079` Rule (`comparison_mode`) | `WHO_GDWQ_4ED` Rule (`comparison_mode`) | `is_directly_comparable` | Verification & Comparability Rationale |
|---|---|---|---|---|---|
| `ph` | pH units | `6.5 – 8.5` (`range`) | `6.5 – 8.5` (`range`) | NDWQS: `1`, WHO: `1` | Direct parameter and unit match; WHO operational guideline range. |
| `Turbidity` | NTU | `<= 5.0` (`max_only`) | `<= 5.0` (`max_only`) | NDWQS: `1`, WHO: `1` | Direct parameter and unit match; WHO acceptability guideline. |
| `Hardness` | mg/L (as CaCO₃) | `<= 500.0` (`max_only`) | `<= 300.0` (`max_only`) | NDWQS: `1`, WHO: `1` | Direct match; WHO 300 mg/L is a taste/scale acceptability threshold rather than a strict health limit (noted in `scientific_note`). |
| `Sulfate` | mg/L (SO₄²⁻) | `<= 250.0` (`max_only`) | `<= 250.0` (`max_only`) | NDWQS: `1`, WHO: `1` | Direct parameter and unit match; WHO acceptability threshold. |
| `Conductivity` | µS/cm | `<= 1500.0` (`max_only`) | `informational_only` | NDWQS: `1`, WHO: `0` | Direct match for NDWQS 2079; WHO GDWQ does not set a direct numeric conductivity guideline. |
| `Chloramines` | ppm (mg/L), total chloramines | `informational_only` | `<= 3.0` (`max_only`) | NDWQS: `0`, WHO: `1` | NDWQS specifies free residual chlorine (`0.10–0.50 mg/L`), not total chloramines, so NDWQS is `informational_only`. WHO sets `3 mg/L` for monochloramine (flagged in `scientific_note` that dataset records total `Chloramines`). |
| `Solids` | ppm (training mean ≈ `22,006` ppm) | `informational_only` | `informational_only` | NDWQS: `0`, WHO: `0` | **Not directly comparable:** NDWQS (`1000 mg/L`) and WHO (`600–1000 mg/L` palatability) apply specifically to **Total Dissolved Solids (TDS)**. The Kaggle dataset's `Solids` column averages ~22,006 ppm without verified analytical method/unit equivalence to regulatory TDS. Retained as `informational_only` to prevent false violations. |
| `Trihalomethanes` | µg/L, aggregate THMs (training mean ≈ `66.67` µg/L) | `informational_only` | `informational_only` | NDWQS: `0`, WHO: `0` | **Not directly comparable:** WHO GDWQ (4th Ed.) sets **compound-specific** limits (chloroform 300 µg/L, bromoform 100 µg/L, dibromochloromethane 100 µg/L, bromodichloromethane 60 µg/L) with a fractional-sum rule ($\sum C_i / GV_i \le 1$), not a single aggregate THM ceiling; NDWQS 2079 does not define a matching single aggregate THM limit. Because individual THM species are absent, retained as `informational_only`. |
| `Organic_carbon` | ppm (mg/L) TOC (training mean ≈ `14.27` ppm) | `informational_only` | `informational_only` | NDWQS: `0`, WHO: `0` | **Not directly comparable:** Neither NDWQS 2079 nor WHO GDWQ (4th Ed.) establishes a fixed numeric health limit for Total Organic Carbon; WHO treats TOC as a water-treatment / disinfection-byproduct precursor indicator. Retained as `informational_only`. |

#### Separate Microbiological Disclaimer (Never Part of the 9 Physicochemical Inputs)
Microbiological indicators (**E. coli** and **Total Coliforms**, 0 CFU / 100 mL under both NDWQS 2079 and WHO GDWQ) are **completely absent** from Purity's nine physicochemical parameters. Purity does **not** store, impute, invent, or evaluate microbiological measurements. Every assessment detail and report payload emits a separate `disclaimers.microbiological` block stating that physicochemical ML prediction and standards screening cannot confirm microbiological safety and that certified laboratory testing for *E. coli* and Total Coliforms is mandatory before potable use.

---

## 9. Legacy Data Preservation and Staged Migration Plan

### 9.1 Non-Destructive Preservation Guarantees
- `prediction_history` (**44 rows**): Untouched (no `ALTER`, `UPDATE`, `DELETE`, or `DROP`).
- `water_samples` (**4 rows**): Preserved in place; only additive columns added; existing `DECIMAL` columns, `AUTO_INCREMENT=20`, `user_id`, and redundant index `idx_samples_code` untouched.
- `predictions` (**12 rows**): Untouched; `fk_predictions_sample -> water_samples(id)` preserved.
- `standards_evaluations` (**0 rows**): Untouched; `fk_standards_sample -> water_samples(id)` preserved.
- `users` (**0 rows**): Preserved in place; `'user'` retained in `ENUM('user','assessor','admin')`; redundant index `idx_users_email` untouched.
- **Zero Synthetic Backfill:** Legacy `prediction_history` and `predictions` rows are **never** auto-converted into `assessments` or assigned to any user.

### 9.2 MariaDB DDL Implicit-Commit Constraint
In MariaDB `10.4.32`, DDL statements (`CREATE TABLE`, `ALTER TABLE`, `DROP TABLE`, `ADD CONSTRAINT`) trigger **implicit commits**. Consequently, a multi-statement schema migration **cannot** be wrapped in a single atomic `BEGIN ... COMMIT` transaction. To guarantee safety and recoverability, Phase 2 migrations are structured as **small, idempotent, checkpointed stages** (`M0`–`M6`) with explicit pre/post verification and per-stage rollback procedures.

### 9.3 Staged Execution Order (For Future Phase 2 Implementation — NOT Executed Now)

1. **Stage M0 – Pre-Migration Backup & Baseline Checkpoint:**
   - Pause writes to `purity_db` (maintenance window).
   - Execute verified logical backup: `mysqldump --single-transaction --routines --triggers purity_db > backups/purity_db_pre_phase2_YYYYMMDD_HHMMSS.sql`.
   - Verify backup file is non-empty, contains all 5 table definitions and data, and record its SHA-256 checksum.
   - Capture baseline row counts for all 5 existing tables (`44`, `4`, `12`, `0`, `0`).
2. **Stage M1 – Create `schema_migrations` (`001_schema_migrations.sql`):**
   - Apply `001_schema_migrations.sql`, insert version `'001'`, verify table exists.
   - *Checkpoint:* Confirm `schema_migrations` contains `'001'`.
3. **Stage M2 – Additive Extensions to `users` and `water_samples` (`002_extend_users_and_samples.sql`):**
   - Apply `ADD COLUMN IF NOT EXISTS` and `ADD INDEX IF NOT EXISTS`, then guard each `ADD CONSTRAINT` via `INFORMATION_SCHEMA.TABLE_CONSTRAINTS` check.
   - Record version `'002'` in `schema_migrations`.
   - *Checkpoint:* Verify new columns/FKs exist, existing indexes (`idx_users_email`, `idx_samples_code`) remain intact, and `water_samples` still has exact count `4`.
4. **Stage M3 – Create New Core Tables (`003_create_core_tables.sql`):**
   - **Pre-Check & Write-Ahead Tracking:** First query `INFORMATION_SCHEMA.TABLES` for all eight Stage M3 tables (never assume a missing `'003'` row means zero tables exist). If `'003'` is absent and `1..8` tables already exist, halt and record `status = 'failed'` for reconciliation. Otherwise, insert/commit `('003', 'create_core_tables', <checksum>, 'in_progress')` in `schema_migrations` **before** executing the first DDL statement.
   - Create tables in strict FK dependency order: `assessments` → `assessment_parameter_snapshots` → `assessment_model_results` → `water_quality_standard_versions` → `water_quality_standard_rules` → `assessment_standards_evaluations` → `activity_logs` → `system_settings`.
   - If any DDL statement fails partway through, immediately record `status = 'failed'`, `error_message`, and `details_json` (listing which of the 8 tables currently exist in `INFORMATION_SCHEMA.TABLES`) and halt.
   - *Checkpoint:* Verify all 8 new tables and all expected FKs/`CHECK` constraints exist via `INFORMATION_SCHEMA`, and **only then** update `'003'` to `status = 'applied'` and `applied_at = CURRENT_TIMESTAMP`.
5. **Stage M4 – Seed Immutable Reference Standards & Operational Settings (`004_seed_standards_and_settings.sql`):**
   - Runs as a **true DML transaction** (`START TRANSACTION ... COMMIT`, rollback on any error): idempotently seeds `NDWQS_2079` v`2079.1` (9 rules) and `WHO_GDWQ_4ED` v`4.0` (9 rules) as active versions, plus default non-secret `system_settings`.
   - Record version `'004'` in `schema_migrations`.
   - *Checkpoint:* Verify 2 active standard versions and 18 rule rows exist.
6. **Stage M5 – Interactive Admin Bootstrap (`backend/scripts/bootstrap_admin.py`):**
   - Operator runs `python -m backend.scripts.bootstrap_admin` interactively to create the initial `admin` account (`getpass` password prompt, password policy validation, `werkzeug.security` hashing). Never seeds a hardcoded password in SQL or code.
   - *Checkpoint:* Confirm at least 1 active `admin` exists in `users`.
7. **Stage M6 – Final Post-Migration Verification:**
   - Run full read-only verification suite (Section 14.1) before reopening application traffic.

---

## 10. Complete API Contract Specifications

### 10.1 Common Conventions
- **Base Prefix:** `/api`
- **Success Envelope:** `{ "success": true, "data": { ... }, "meta": { ... } }` *(legacy endpoints preserve backward-compatible top-level keys where existing tests require them)*.
- **Error Envelope:** `{ "success": false, "error": { "code": "<ERROR_CODE>", "message": "<Human-readable message>", "details": { ... } } }`
- **Standard Status Codes:** `200 OK`, `201 Created`, `400 Bad Request`, `401 Unauthorized`, `403 Forbidden`, `404 Not Found`, `409 Conflict`, `422 Unprocessable Entity`, `500 Internal Server Error`, `503 Service Unavailable`.
- **CSRF Requirement:** Every state-changing request (`POST`, `PUT`, `PATCH`, `DELETE`) — **including `POST /api/auth/login`** — requires a valid `X-CSRF-Token` header matching the session cookie's `csrf_token` (obtained beforehand via `GET /api/auth/csrf`). Only `POST /api/predict` (temporary legacy compatibility) is exempt while retained for legacy tests, and will be restricted before final redesigned release.
- **Status Legend:** **[Existing Implemented]**, **[Existing Requiring Modification]**, **[Proposed New]**.

---

### 10.2 Health & Legacy Compatibility Module

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/health` | **Existing Requiring Modification** | Public | Liveness, model readiness, DB connectivity, and non-sensitive `schema_version` / `auth_configured` flags. | None | `200`: `{ status, service, models_loaded, database: { connected, ... }, schema_version }` | `503` if degraded | Read (ping) |
| `POST /api/predict` | **Existing Requiring Modification** | Temporary Public *(restrict before redesigned release)* | Preserved temporarily for backward compatibility and existing tests. Does **not** create `assessments` rows; new assessment workflows MUST use `POST /api/assessments`. Controlled by config/setting so it can be restricted/disabled prior to release. | JSON with 9 canonical feature keys. | `200`: Existing `predictions`, `input_summary`, `history_id`, `model_release_version`. | `400`, `403` (when disabled), `422`, `503` | Write (`prediction_history` if DB online) |
| `GET /api/history` | **Existing Requiring Modification** | **`admin` ONLY** *(see test-config note below)* | Lists the 44 preserved unowned `prediction_history` records. **Never exposed to `assessor` users.** | Query: `limit` (1–100, default 20), `offset` (>=0). | `200`: `{ records, pagination: { limit, offset, total } }` | `400`, `401`, `403`, `503` | Read (`prediction_history`) |
| `GET /api/history/<int:id>` | **Existing Requiring Modification** | **`admin` ONLY** *(see test-config note below)* | Retrieves a single legacy `prediction_history` row by ID. **Never exposed to `assessor` users.** | Path: `id` | `200`: `{ record }` | `401`, `403`, `404`, `503` | Read (`prediction_history`) |

> **Production vs. Test-Environment Policy for Legacy `/api/history*`:**  
> In `DevelopmentConfig` and `ProductionConfig`, `GET /api/history` and `GET /api/history/<id>` strictly enforce `@login_required` + `@require_role("admin")` (`401` unauthenticated, `403` for `assessor`). To preserve existing Phase 1 / Stage 7 automated tests without exposing legacy records in production, `TestingConfig` may set an explicit test-only flag `LEGACY_HISTORY_AUTH_BYPASS_IN_TESTS = True`, which is **hard-ignored** unless `app.config["TESTING"] is True`. New Phase 2 tests will explicitly verify `401`/`403` enforcement with this flag set to `False`.

---

### 10.3 Authentication Module (`/api/auth`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/auth/csrf` | **Proposed New** | Public | Initializes a pre-login signed session cookie containing a fresh 32-byte `csrf_token` (or returns the existing one) for the SPA before login or mutations. | None | `200`: `{ success: true, data: { csrf_token } }` | `500` | None |
| `POST /api/auth/login` | **Proposed New** | Public *(requires pre-login `X-CSRF-Token`)* | Verifies `X-CSRF-Token`, authenticates `identifier` (`username` or `email`) + `password`, rejects inactive accounts or legacy `'user'` role (`403`), clears prior session payload, populates signed cookie (`user_id`, `role`, `auth_version`, fresh `csrf_token`, `issued_at`, `last_activity_at`), updates `last_login_at`, logs event. | JSON: `{ identifier, password }` + Header `X-CSRF-Token` | `200`: `{ success: true, data: { user: { id, username, email, full_name, role }, csrf_token } }` | `400`, `401`, `403` (CSRF / inactive / legacy `'user'` role), `429`, `503` | Read (`users`), Write (`users.last_login_at`, `activity_logs`) |
| `POST /api/auth/logout` | **Proposed New** | Authenticated | Verifies `X-CSRF-Token`, clears Flask signed session cookie (`session.clear()`), optionally increments `users.auth_version` if `all_sessions=true` is requested, logs logout. | Optional JSON `{ all_sessions?: boolean }` + `X-CSRF-Token` | `200`: `{ success: true, data: { message: "Signed out." } }` | `401`, `403` (CSRF) | Write (`activity_logs`, optionally `users.auth_version`) |
| `GET /api/auth/me` | **Proposed New** | Authenticated | Verifies signed cookie + live DB `is_active` & `auth_version` match; returns current user profile and `csrf_token`. | Session cookie | `200`: `{ success: true, data: { user: { id, username, email, full_name, role, is_active, last_login_at }, csrf_token } }` | `401` | Read (`users`) |
| `PATCH /api/auth/password` | **Proposed New** | Authenticated | Verifies `current_password`, updates `password_hash` & `password_changed_at`, **increments `users.auth_version`**, and re-signs the current user's session cookie with the new `auth_version` (immediately invalidating all other existing cookies for that user). | JSON: `{ current_password, new_password }` + `X-CSRF-Token` | `200`: `{ success: true, data: { message: "Password updated.", csrf_token } }` | `400`, `401`, `403`, `422` | Read/Write (`users`, `activity_logs`) |

---

### 10.4 Users Management Module (`/api/users` — Admin Only)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/users` | **Proposed New** | `admin` | Paginated user list (`role`, `is_active`, `q`, `page`, `per_page`). Never returns `password_hash`. | Query params | `200`: `{ success: true, data: { items: [...] }, meta: { page, per_page, total } }` | `401`, `403` | Read (`users`) |
| `POST /api/users` | **Proposed New** | `admin` | Creates a new `admin` or `assessor` account (rejects `'user'` role on creation). | JSON: `{ username, email, full_name, role, password }` + `X-CSRF-Token` | `201`: `{ success: true, data: { user } }` | `400`, `401`, `403`, `409`, `422` | Write (`users`, `activity_logs`) |
| `GET /api/users/<int:user_id>` | **Proposed New** | `admin` | Fetches single user detail + activity counts. | Path: `user_id` | `200`: `{ success: true, data: { user, stats } }` | `401`, `403`, `404` | Read (`users`, `assessments`, `water_samples`) |
| `PATCH /api/users/<int:user_id>` | **Proposed New** | `admin` | Updates `full_name`, `email`, `role` (`admin`/`assessor`), or `is_active`. Prevents deactivating/demoting the last active admin. **Automatically increments `users.auth_version`** whenever `role` changes or `is_active` becomes `0`, immediately invalidating that user's signed cookies. | JSON partial fields + `X-CSRF-Token` | `200`: `{ success: true, data: { user } }` | `400`, `401`, `403`, `404`, `409`, `422` | Read/Write (`users`, `activity_logs`) |
| `POST /api/users/<int:user_id>/reset-password` | **Proposed New** | `admin` | Resets a user's password, updates `password_changed_at`, and **increments `users.auth_version`** to invalidate all prior sessions. | JSON: `{ new_password }` + `X-CSRF-Token` | `200`: `{ success: true, data: { message } }` | `401`, `403`, `404`, `422` | Write (`users`, `activity_logs`) |

---

### 10.5 Water Samples Module (`/api/samples`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/samples` | **Proposed New** | `admin`, `assessor` | Paginated, searchable sample list. **Strict ownership:** `assessor` sees only `user_id = current_user.id`; `admin` sees all (including legacy `user_id IS NULL` samples). Filters: `q`, `source_type`, `include_archived`, `date_from`, `date_to`, `sort_by`, `sort_dir`, `page`, `per_page`. | Query params | `200`: `{ success: true, data: { items: [...] }, meta: { page, per_page, total } }` | `400`, `401`, `403` | Read (`water_samples`) |
| `POST /api/samples` | **Proposed New** | `admin`, `assessor` | Registers a new water sample owned by `current_user.id` with unique `sample_code`, metadata, and optional 9 physicochemical values. | JSON + `X-CSRF-Token` | `201`: `{ success: true, data: { sample } }` | `400`, `401`, `403`, `409`, `422` | Write (`water_samples`, `activity_logs`) |
| `GET /api/samples/<int:sample_id>` | **Proposed New** | `admin`, owner `assessor` | Returns full sample details plus linked `assessments` summary. Returns `403` if an `assessor` requests another user's sample. | Path: `sample_id` | `200`: `{ success: true, data: { sample, assessments: [...] } }` | `401`, `403`, `404` | Read (`water_samples`, `assessments`) |
| `PATCH /api/samples/<int:sample_id>` | **Proposed New** | `admin`, owner `assessor` | Updates sample metadata or latest measurements. **Does NOT alter past `assessment_parameter_snapshots`.** | JSON partial fields + `X-CSRF-Token` | `200`: `{ success: true, data: { sample } }` | `400`, `401`, `403`, `404`, `409`, `422` | Read/Write (`water_samples`, `activity_logs`) |
| `DELETE /api/samples/<int:sample_id>` | **Proposed New** | `admin`, owner `assessor` | **Soft-archives** sample (`is_archived = 1`, `archived_at = NOW()`). Never hard-deletes, protecting legacy `predictions` and `assessments`. | Path: `sample_id` + `X-CSRF-Token` | `200`: `{ success: true, data: { id, is_archived: true } }` | `401`, `403`, `404` | Write (`water_samples`, `activity_logs`) |

---

### 10.6 Assessments Module (`/api/assessments`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `POST /api/assessments` | **Proposed New** | `admin`, `assessor` | Executes an atomic assessment: validates inputs (`registered_sample` requires non-null owned/admin-accessible `sample_id`; `manual` requires `sample_id = null`), runs `ModelService` and `StandardsService` (against active standard versions) in memory, then persists `assessments` + `assessment_parameter_snapshots` + `assessment_model_results` + `assessment_standards_evaluations` + `activity_logs` in **one DB transaction**. | JSON: `{ source_mode, sample_id?, parameters?, sample_context?, execution_mode, model_key?, standard_codes?, notes? }` + `X-CSRF-Token` | `201`: `{ success: true, data: { assessment, snapshot, model_results, standards_evaluations, disclaimers } }` | `400`, `401`, `403`, `404`, `422`, `503` | Read (`water_samples`, `water_quality_standard_versions/rules`), Write (5 tables atomically) |
| `GET /api/assessments` | **Proposed New** | `admin`, `assessor` | Paginated list of assessments. **Strict ownership:** `assessor` sees only `created_by_user_id = current_user.id`; `admin` sees all. Filters: `q`, `source_mode`, `execution_mode`, `predicted_class`, `standards_status`, `sample_id`, `date_from`, `date_to`, `sort_by`, `sort_dir`, `page`, `per_page`. | Query params | `200`: `{ success: true, data: { items: [...] }, meta: { page, per_page, total } }` | `400`, `401`, `403` | Read (`assessments`, `assessment_parameter_snapshots`, `users`) |
| `GET /api/assessments/<int:assessment_id>` | **Proposed New** | `admin`, owner `assessor` | Returns complete immutable assessment bundle (header, full-precision parameter snapshot, model results, standards evaluations, and separate microbiological disclaimer). | Path: `assessment_id` | `200`: `{ success: true, data: { assessment, snapshot, model_results, standards_evaluations, disclaimers } }` | `401`, `403`, `404` | Read (`assessments` + 3 child tables) |
| `PATCH /api/assessments/<int:assessment_id>/notes` | **Proposed New** | `admin`, owner `assessor` | Updates **only** `assessments.notes`. Parameters, model outputs, and standards evaluations remain strictly immutable. | JSON: `{ notes }` + `X-CSRF-Token` | `200`: `{ success: true, data: { id, notes } }` | `400`, `401`, `403`, `404` | Write (`assessments.notes`, `activity_logs`) |
| `POST /api/assessments/compare` | **Proposed New** | `admin`, `assessor` | Side-by-side read-only comparison of 2–5 assessment IDs (verifying ownership/admin permission on every ID). | JSON: `{ assessment_ids: [...] }` + `X-CSRF-Token` | `200`: `{ success: true, data: { assessments, parameter_deltas } }` | `400`, `401`, `403`, `404` | Read (`assessments` + child tables) |

> **Permanent Retention Note:** No `DELETE /api/assessments/<assessment_id>` endpoint exists. Historical assessments and their immutable snapshots, model results, and standards evaluations are permanently retained through normal application operations.

---

### 10.7 Models & Immutable Standards Module (`/api/models`, `/api/standards`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/models` | **Existing Implemented** | Public | Returns verified Stage 6/7 production model metadata, hyperparameters, thresholds, scoring modes, and outer-test metrics from `models/final/manifest.json`. | None | `200`: Existing model manifest JSON payload. | `503` | None (file artifact) |
| `GET /api/standards` | **Proposed New** | Public | Returns currently **active** standard versions and their immutable 9-parameter rules (`NDWQS_2079`, `WHO_GDWQ_4ED`), plus the separate microbiological disclaimer. | Query: `standard_code?` | `200`: `{ success: true, data: { standards: [...], microbiological_disclaimer } }` | `400`, `503` | Read (`water_quality_standard_versions`, `water_quality_standard_rules`) |
| `GET /api/standards/versions` | **Proposed New** | `admin` | Lists all historical and active standard versions (with usage count in `assessment_standards_evaluations`). | Query: `standard_code?` | `200`: `{ success: true, data: { versions: [...] } }` | `401`, `403` | Read (`water_quality_standard_versions`, `assessment_standards_evaluations`) |
| `POST /api/standards/versions` | **Proposed New** | `admin` | Publishes a **new immutable standard version** with its complete 9-parameter rule set (and optional `activate: true`, which atomically deactivates prior versions of the same `standard_code`). | JSON: `{ standard_code, standard_version, standard_name, release_notes?, activate?, rules: [...] }` + `X-CSRF-Token` | `201`: `{ success: true, data: { version, rules } }` | `400`, `401`, `403`, `409` (duplicate code+version), `422` | Write (`water_quality_standard_versions`, `water_quality_standard_rules`, `activity_logs`) |
| `PATCH /api/standards/versions/<int:version_id>/status` | **Proposed New** | `admin` | **Activates or deactivates** an existing standard version without modifying any numerical limits or parameter definitions. Rejects any payload attempting to edit rules (`400`/`409`). | JSON: `{ is_active: true\|false }` + `X-CSRF-Token` | `200`: `{ success: true, data: { version } }` | `400`, `401`, `403`, `404`, `409` | Write (`water_quality_standard_versions`, `activity_logs`) |

> **Explicit Immutability Enforcement:** There is **no** `PUT`/`PATCH` endpoint for `water_quality_standard_rules`. Any attempt to modify an existing standard version's limits or parameter definitions is rejected with `405 METHOD_NOT_ALLOWED` or `409 CONFLICT` directing the caller to create a new version via `POST /api/standards/versions`.

---

### 10.8 Analytics & Reports Module (`/api/analytics`, `/api/reports`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/analytics/overview` | **Proposed New** | `admin`, `assessor` | Dashboard KPI summary (total samples, total assessments, potability distribution, standards compliance breakdown, model agreement rate, daily trend). Scoped strictly to `current_user.id` for `assessor`, system-wide (or `scope=mine`) for `admin`. | Query: `date_from?`, `date_to?`, `scope?` | `200`: `{ success: true, data: { kpis, potability_distribution, standards_distribution, model_agreement, daily_trend } }` | `400`, `401`, `403` | Read (`assessments`, `water_samples`, `assessment_model_results`, `assessment_standards_evaluations`) |
| `GET /api/analytics/parameters` | **Proposed New** | `admin`, `assessor` | Aggregated descriptive statistics (min, max, mean, violation frequency) across scoped `assessment_parameter_snapshots`. Never exposes training dataset rows. | Query: `date_from?`, `date_to?`, `source_type?` | `200`: `{ success: true, data: { parameter_stats: [...] } }` | `400`, `401`, `403` | Read (`assessment_parameter_snapshots`, `assessments`) |
| `GET /api/reports/assessments/<int:assessment_id>` | **Proposed New** | `admin`, owner `assessor` | Returns complete structured JSON payload for the frontend's **client-side print-to-PDF** report view (header, assessor info, immutable parameter snapshot, model outputs with exact score disclaimers, NDWQS/WHO compliance table, separate microbiological disclaimer). | Path: `assessment_id` | `200`: `{ success: true, data: { report_header, sample_snapshot, model_results, standards_evaluations, methodology_notes, disclaimers } }` | `401`, `403`, `404` | Read (`assessments` + child tables, `users`, `system_settings`) |
| `GET /api/reports/assessments/export.csv` | **Proposed New** | `admin`, `assessor` | Streams RFC-4180 CSV export of scoped assessments (formula-injection sanitized). Logs export in `activity_logs`. | Query filters | `200` (`text/csv; charset=utf-8`) | `400`, `401`, `403` | Read (`assessments` + snapshots + primary model), Write (`activity_logs`) |

---

### 10.9 Administration Module (`/api/admin`)

| Endpoint | Status | Role | Purpose | Request | Success Response | Errors | DB R/W |
|---|---|---|---|---|---|---|---|
| `GET /api/admin/activity-logs` | **Proposed New** | `admin` | Paginated audit trail viewer (`actor_user_id`, `action`, `entity_type`, `status`, `date_from`, `date_to`, `page`, `per_page`). | Query params | `200`: `{ success: true, data: { items: [...] }, meta: { page, per_page, total } }` | `401`, `403` | Read (`activity_logs`, `users`) |
| `GET /api/admin/settings` | **Proposed New** | `admin` | Returns all non-secret `system_settings` entries. | None | `200`: `{ success: true, data: { settings: [...] } }` | `401`, `403` | Read (`system_settings`) |
| `PATCH /api/admin/settings` | **Proposed New** | `admin` | Batch-updates allowlisted non-secret operational settings. | JSON: `{ settings: { key: value, ... } }` + `X-CSRF-Token` | `200`: `{ success: true, data: { settings: [...] } }` | `400`, `401`, `403`, `422` | Write (`system_settings`, `activity_logs`) |
| `GET /api/admin/system-status` | **Proposed New** | `admin` | Returns DB table row counts (including legacy tables), applied `schema_migrations`, model release version, and pool health — never exposing credentials or secrets. | None | `200`: `{ success: true, data: { database, migrations, models, table_counts } }` | `401`, `403` | Read (`INFORMATION_SCHEMA`, `schema_migrations`) |

---

## 11. Proposed Layered Backend Directory Structure

```text
backend/
├── app/
│   ├── __init__.py                    # Flask app factory, signed-cookie session/CORS/CSRF setup, error handlers
│   ├── config.py                      # Env-driven config + SESSION_COOKIE_* & TestingConfig legacy flags
│   ├── auth/                          # NEW: Signed-cookie session lifecycle, CSRF, RBAC decorators
│   │   ├── __init__.py
│   │   ├── decorators.py              # @login_required (with DB auth_version check), @require_role, @require_csrf
│   │   ├── passwords.py               # werkzeug.security hash/verify + password strength validation
│   │   └── session_manager.py         # Signed cookie payload helpers, CSRF token, absolute/idle timeout checks
│   ├── database/
│   │   ├── connection.py              # Existing MySQLConnectionPool + get_db_connection()
│   │   ├── initializer.py             # Updated to invoke MigrationRunner safely
│   │   ├── migration_runner.py        # NEW: Checkpointed SQL migration executor using schema_migrations
│   │   ├── schema.sql                 # Preserved legacy schema reference
│   │   └── migrations/                # NEW: Ordered, versioned SQL migration files
│   │       ├── 001_schema_migrations.sql
│   │       ├── 002_extend_users_and_samples.sql
│   │       ├── 003_create_core_tables.sql
│   │       └── 004_seed_standards_and_settings.sql
│   ├── repositories/                  # Parameterized SQL data-access layer (zero business logic)
│   │   ├── __init__.py
│   │   ├── prediction_repository.py   # Existing (legacy prediction_history)
│   │   ├── user_repository.py         # NEW
│   │   ├── sample_repository.py       # NEW
│   │   ├── assessment_repository.py   # NEW (atomic multi-table inserts on shared conn)
│   │   ├── standard_repository.py     # NEW (immutable versions & rules)
│   │   ├── analytics_repository.py    # NEW
│   │   ├── activity_repository.py     # NEW
│   │   └── settings_repository.py     # NEW
│   ├── services/                      # Business logic, orchestration, transaction boundaries
│   │   ├── __init__.py
│   │   ├── model_service.py           # Existing (Stage 6/7 custom NumPy/Pandas inference — UNCHANGED)
│   │   ├── auth_service.py            # NEW
│   │   ├── user_service.py            # NEW
│   │   ├── sample_service.py          # NEW
│   │   ├── standards_service.py       # NEW (evaluates raw parameters against active immutable version)
│   │   ├── assessment_service.py      # NEW (in-memory ML+standards, then 1 atomic DB transaction)
│   │   ├── analytics_service.py       # NEW
│   │   ├── report_service.py          # NEW (print-to-PDF JSON + formula-sanitized CSV)
│   │   └── audit_service.py           # NEW
│   ├── validation/                    # Request schema & input validation
│   │   ├── __init__.py
│   │   ├── water_params.py            # Canonical 9-feature float64 validation
│   │   ├── auth_schemas.py            # NEW
│   │   ├── sample_schemas.py          # NEW
│   │   ├── assessment_schemas.py      # NEW
│   │   └── query_schemas.py           # NEW (pagination, date ranges, sort-column allowlists)
│   └── routes/                        # Thin HTTP controllers
│       ├── __init__.py                # Registers all child blueprints under /api
│       ├── health.py                  # Existing (minor status enrichment)
│       ├── model_info.py              # Existing
│       ├── prediction.py              # Existing (temporary legacy compatibility)
│       ├── history.py                 # Existing (admin-only in redesigned app; TestingConfig compat)
│       ├── auth.py                    # NEW
│       ├── users.py                   # NEW
│       ├── samples.py                 # NEW
│       ├── assessments.py             # NEW
│       ├── standards.py               # NEW
│       ├── analytics.py               # NEW
│       ├── reports.py                 # NEW
│       └── admin.py                   # NEW
├── database/                          # EXISTING DUPLICATE PACKAGE — RETAINED UNTOUCHED IN PHASE 2
├── ml/                                # Existing custom NumPy/Pandas ML code — DO NOT MODIFY
└── scripts/
    └── bootstrap_admin.py             # NEW: Interactive one-time admin account creator (no hardcoded password)
```

---

## 12. Security and Authorization Considerations

### 12.1 Flask Signed-Cookie Session Architecture & Application-Enforced Controls

**Core Mechanism Clarification:**  
Flask's built-in `session` uses **`itsdangerous` HMAC-signed client-side cookies**, **not** a server-side session store. The cookie payload is Base64-encoded (tamper-evident, **not** encrypted — so secrets or sensitive PII must never be placed inside it) and verified using `app.config["SECRET_KEY"]`.

Because a signed cookie is stateless on its own, **Flask's default session alone cannot immediately revoke an already-issued cookie** when a user changes their password, is deactivated, or has their role downgraded. Rather than adding an unnecessary external dependency (e.g., Redis or `Flask-Session`), Purity pairs Flask's signed cookies with a lightweight, database-verified **`users.auth_version`** counter:

| Security Requirement | Enforced by Flask Default Session? | Enforced by Purity Application Logic (`backend/app/auth/`) |
|---|---|---|
| Cookie tamper-resistance (HMAC signature) | **Yes** (using `SECRET_KEY`) | Require env-supplied >=32-byte `SECRET_KEY` in `ProductionConfig`. |
| HttpOnly / SameSite / Secure flags | **Yes** (via `SESSION_COOKIE_*`) | `HTTPONLY=True`, `SAMESITE="Lax"`, `SECURE=True` in production (`False` only in local HTTP dev/test). |
| Immediate revocation on password change | No | **Yes:** `PATCH /api/auth/password` and `POST /api/users/<id>/reset-password` atomically increment `users.auth_version`. Every authenticated request compares `session["auth_version"] == db_user.auth_version`; mismatches are rejected with `401`. |
| Immediate revocation on deactivation / role change | No | **Yes:** `PATCH /api/users/<id>` increments `users.auth_version` on role change or `is_active = 0`; every authenticated request also checks `db_user.is_active == 1` and refreshes `g.current_user.role` from the DB. |
| Absolute session expiration (e.g., 8 hours) | Partially (`Max-Age` cookie attribute only) | **Yes:** Store `issued_at` (UTC epoch) in the signed cookie and reject requests where `now - issued_at > MAX_SESSION_AGE_SECONDS` (8h), preventing replay of an older cookie with a forged browser clock. |
| Idle timeout (e.g., 60 minutes) | No | **Yes:** Store `last_activity_at` (UTC epoch) in the signed cookie; reject if `now - last_activity_at > IDLE_TIMEOUT_SECONDS`, otherwise refresh `last_activity_at` on active requests. |
| Pre-login & authenticated CSRF protection | No | **Yes:** Session-bound `csrf_token` verified via `hmac.compare_digest` against `X-CSRF-Token` header on all state-changing requests including `POST /api/auth/login`. |

### 12.2 Complete Session Lifecycle

1. **Pre-Login Bootstrap (`GET /api/auth/csrf`):** Issues a signed pre-login cookie containing only `csrf_token` (32-byte `secrets.token_urlsafe(32)`). No `user_id` is present.
2. **Login (`POST /api/auth/login`):**
   - Verifies `X-CSRF-Token` against `session["csrf_token"]` (prevents login CSRF attacks where an attacker forces a victim's browser to authenticate into an attacker-controlled account).
   - Validates `identifier` and `password` via `werkzeug.security.check_password_hash`.
   - Rejects `is_active == 0` or legacy `role == 'user'` with `403`.
   - Calls `session.clear()` (prevents any pre-login state carryover), sets `session.permanent = True`, and populates: `user_id`, `role`, `auth_version` (from DB), a **newly generated** `csrf_token`, `issued_at`, and `last_activity_at`.
3. **Authenticated Request Verification (`@login_required`):**
   - Verifies `user_id`, `auth_version`, `issued_at`, and `last_activity_at` exist in the signed cookie.
   - Enforces absolute expiration (8h) and idle timeout (60m).
   - Fetches `(id, username, role, is_active, auth_version)` from `users`; if missing, `is_active != 1`, or `db.auth_version != session["auth_version"]`, clears the session cookie and returns `401 UNAUTHORIZED`.
4. **Logout (`POST /api/auth/logout`):**
   - Verifies `X-CSRF-Token` and calls `session.clear()` so Flask sends an expired cookie to the browser.
   - *Signed-cookie limitation note:* Clearing the cookie removes it from the user's browser, while any previously exfiltrated copy would remain valid until idle/absolute expiry unless `users.auth_version` is incremented. Per confirmed design, normal logout clears the current browser cookie, and passing `{ "all_sessions": true }` increments `users.auth_version` to immediately invalidate all sessions across devices.
5. **Password Change / Admin Password Reset:**
   - Atomically updates `password_hash`, `password_changed_at`, and `auth_version = auth_version + 1`.
   - For self-service password change, re-signs the caller's current cookie with the new `auth_version` and a fresh `csrf_token`, while all other previously issued cookies are immediately rejected.
6. **Account Deactivation / Role Change:**
   - Atomically updates `is_active` / `role` and increments `auth_version = auth_version + 1`, invalidating all active cookies immediately on the next request.
7. **Session Fixation Considerations:**
   - Because Flask signs cookies server-side with `SECRET_KEY`, an attacker cannot forge an arbitrary session ID or payload. Calling `session.clear()` and issuing a freshly generated `csrf_token` upon login additionally prevents any pre-login cookie state from persisting across the authentication boundary.

### 12.3 CORS Configuration for Credentialed Sessions
Update `backend/app/__init__.py` in Phase 2 implementation:
- `CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}}, supports_credentials=True, allow_headers=["Content-Type", "X-CSRF-Token"], methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])`
- Wildcard `"*"` origins are strictly prohibited whenever `supports_credentials=True`.

### 12.4 Password Policy, RBAC & Data-Leakage Controls
- **Passwords:** `werkzeug.security.generate_password_hash` / `check_password_hash`; minimum 10 characters with mixed character classes; never logged or serialized.
- **RBAC Matrix:**
  - **Public:** `/api/health`, `/api/models`, `/api/standards`, `/api/auth/csrf`, `/api/auth/login`, temporary `/api/predict` (until pre-release restriction).
  - **`assessor`:** Strictly own `water_samples` (`user_id = current_user.id`), strictly own `assessments` (`created_by_user_id = current_user.id`), own `reports`, own scoped `analytics`, own password change. **Denied** `/api/history*`, `/api/users*`, `/api/admin*`, and standard-version mutations.
  - **`admin`:** All `assessor` capabilities across all users, plus `/api/history*`, `/api/users*`, `/api/standards/versions*`, `/api/admin*`.
  - **Legacy `'user'` role:** Preserved in DB `ENUM`, denied login with `403 FORBIDDEN`.
- **SQL Injection & CSV Formula Injection:** 100% parameterized queries (`%s`), allowlisted `ORDER BY` column/direction maps, and single-quote prefixing (`'`) for exported CSV cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r`.
- **Training Data & Secret Isolation:** Never expose `data/water_potability.csv`, `.env`, DB credentials, or stack traces.

---

## 13. Transaction and Data-Integrity Considerations

### 13.1 Atomic Multi-Table DML Transactions
- **Assessment Creation (`POST /api/assessments`):** Performs all CPU-bound ML inference (`ModelService`) and standards evaluation (`StandardsService`) **in memory first** (holding no DB connection), then opens a single `with get_db_connection() as conn:` transaction to insert into `assessments`, `assessment_parameter_snapshots`, `assessment_model_results`, `assessment_standards_evaluations`, and `activity_logs`. Any exception triggers `conn.rollback()`, preventing partial/orphaned assessments.
- **Standard Version Activation (`PATCH /api/standards/versions/<id>/status`):** Runs inside a single transaction (`UPDATE ... SET is_active = 0 WHERE standard_code = %s` followed by `UPDATE ... SET is_active = 1 WHERE id = %s`) so a standard code never ends up with two active versions simultaneously.
- **Connection Hygiene:** Keep `autocommit=False` in `MySQLConnectionPool` and always close cursors via context manager or `try/finally`.

### 13.2 Referential Integrity Summary & Rationale Against `ON DELETE CASCADE`
- **`ON DELETE RESTRICT` on Assessment Child Tables (`fk_snapshot_assessment`, `fk_model_results_assessment`, `fk_eval_assessment`):** Because historical assessments are permanently retained and never deleted via application endpoints, `ON DELETE CASCADE` is **not** appropriate here — an accidental direct SQL `DELETE FROM assessments` would silently wipe all child snapshots, model results, and standards evaluations. Using `ON DELETE RESTRICT` ensures child records always remain bound to their parent assessment and actively blocks accidental parent deletion at the database level.
- `assessments.sample_id` → `water_samples(id)` (`ON DELETE RESTRICT`) + `chk_assessments_source_sample` guarantees every `registered_sample` assessment always has a valid `sample_id` and every `manual` assessment always has `sample_id IS NULL`.
- `assessments.created_by_user_id` → `users(id)` (`ON DELETE RESTRICT`) prevents hard-deleting users who authored assessments.
- `assessment_standards_evaluations.standard_version_id` → `water_quality_standard_versions(id)` (`ON DELETE RESTRICT`) prevents deleting any standard version used in historical assessments.
- `water_samples` soft-archiving (`is_archived = 1`) protects legacy `predictions` (`ON DELETE CASCADE`) from accidental deletion.

---

## 14. Migration Verification and Rollback Strategy

### 14.1 Pre- and Post-Migration Read-Only Verification Queries

```sql
-- 1. Verify all 5 legacy tables exist and retain exact row counts
SELECT 'prediction_history' AS tbl, COUNT(*) AS cnt FROM prediction_history
UNION ALL SELECT 'water_samples', COUNT(*) FROM water_samples
UNION ALL SELECT 'predictions', COUNT(*) FROM predictions
UNION ALL SELECT 'standards_evaluations', COUNT(*) FROM standards_evaluations
UNION ALL SELECT 'users', COUNT(*) FROM users;
-- Expected pre-bootstrap: prediction_history = 44, water_samples = 4, predictions = 12, standards_evaluations = 0, users = 0 (or >= 1 after Stage M5)

-- 2. Verify schema_migrations checkpoints and status (every completed stage must be 'applied')
SELECT version, name, status, checksum, started_at, applied_at, updated_at, error_message
FROM schema_migrations
ORDER BY version;

-- 3. Verify legacy redundant indexes were NOT altered or dropped
SELECT TABLE_NAME, INDEX_NAME, GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) AS cols
FROM INFORMATION_SCHEMA.STATISTICS
WHERE TABLE_SCHEMA = 'purity_db' AND TABLE_NAME IN ('users', 'water_samples')
GROUP BY TABLE_NAME, INDEX_NAME;

-- 4. Verify immutable standard versions and 18 rule rows (9 NDWQS_2079 + 9 WHO_GDWQ_4ED)
SELECT v.standard_code, v.standard_version, v.is_active, COUNT(r.id) AS rule_count
FROM water_quality_standard_versions v
LEFT JOIN water_quality_standard_rules r ON r.standard_version_id = v.id
GROUP BY v.id;

-- 5. Verify all foreign keys and DELETE_RULE policies
SELECT TABLE_NAME, CONSTRAINT_NAME, REFERENCED_TABLE_NAME, DELETE_RULE
FROM INFORMATION_SCHEMA.REFERENTIAL_CONSTRAINTS
WHERE CONSTRAINT_SCHEMA = 'purity_db'
ORDER BY TABLE_NAME, CONSTRAINT_NAME;
```

### 14.2 Safeguards & Distinction Between Full Backup Restore vs. Targeted Schema Rollback

> **CRITICAL DATA-PROTECTION RULE:**  
> Never blindly restore the pre-migration `mysqldump` backup **after** the application has been reopened and legitimate post-migration records (`users`, `water_samples`, `assessments`, `activity_logs`) have been created. Doing so would permanently destroy new production data.

| Rollback Mode | When Permitted | Effect on Legacy Data | Effect on Post-Migration Data |
|---|---|---|---|
| **Mode A: Full Pre-Migration Backup Restore** | **ONLY** during the initial migration maintenance window, before the application accepts any live post-migration writes. | Restores exact pre-migration state (`44`, `4`, `12`, `0`, `0`). | Destroys all post-migration writes (hence forbidden once live traffic resumes). |
| **Mode B: Targeted New-Schema Rollback (Per-Stage)** | When a specific stage fails mid-migration OR when rolling back newly introduced objects while preserving all legacy tables/data untouched. | Legacy tables and all legacy rows remain 100% intact. | Removes only the newly introduced tables/columns from the rolled-back stage(s); requires explicit confirmation if any new tables already hold rows. |

### 14.3 Data-Safe Per-Stage Rollback Steps (Targeted Mode B)

Because MariaDB DDL statements commit implicitly, rollback proceeds in reverse stage order from the last completed checkpoint and **must never** silently destroy post-migration application records or delete `system_settings` rows:

- **Pre-Rollback Safety Gate (Handles Complete or Partially Completed Stage M3 Migrations):**  
  Stage M3 may fail partway through, leaving only a subset of its eight tables created. A static `UNION ALL` query across all eight tables would fail on missing tables. Instead, run this two-step MariaDB `10.4.32`-compatible procedure (no dynamic SQL or stored procedures required):

  **Step A – Check Existence of All Eight Stage M3 Tables via `INFORMATION_SCHEMA`:**
  ```sql
  SELECT TABLE_NAME
  FROM INFORMATION_SCHEMA.TABLES
  WHERE TABLE_SCHEMA = 'purity_db'
    AND TABLE_NAME IN (
      'assessments',
      'assessment_parameter_snapshots',
      'assessment_model_results',
      'water_quality_standard_versions',
      'water_quality_standard_rules',
      'assessment_standards_evaluations',
      'activity_logs',
      'system_settings'
    )
  ORDER BY TABLE_NAME;
  ```
  Any of the eight tables absent from this result set is recorded as **not created** (not treated as an error, and never treated as permission to skip checking the tables that *do* exist).

  **Step B – Obtain Exact Row Counts Only for Tables Returned in Step A:**  
  For **every** table returned by Step A (executed individually by the operator, or iterated in Python over a strict allowlist of the eight canonical table names), run:
  ```sql
  -- Execute ONLY for each <existing_table> returned by Step A:
  SELECT '<existing_table>' AS tbl, COUNT(*) AS cnt FROM `<existing_table>`;
  ```

  **Mandatory Decision Rules:**
  1. **Unconditional `system_settings` Protection:** `system_settings` rows must **never** be deleted during rollback — including when they appear to be migration seed rows. If `system_settings` exists and reports `cnt > 0`, Stage M3 rollback **must stop immediately**. Do **not** delete its rows and do **not** drop `system_settings`; instead take a fresh backup and apply a **forward-fix migration**.
  2. **All Other Seven Stage M3 Tables:** If any other existing table reports `cnt > 0`, rollback **must stop immediately** unless every non-zero table is strictly limited to untouched Stage M4 standard-version seed rows (`water_quality_standard_versions` / `water_quality_standard_rules` with `created_by_user_id IS NULL` and `referencing_evals = 0`) whose removal via Stage M4 rollback is explicitly authorized first.
  3. **Partial Safety Checks Prohibited:** A missing table or partial check never authorizes dropping the remaining tables. Stage M3 `DROP TABLE` may proceed **only** when every existing Stage M3 table (including `system_settings`) reports an exact count of `0`.

- **Rollback Stage M4 (Data-Safe Seed Rollback — Never Deletes `system_settings`):**  
  - **`system_settings` Retention Rule:** `system_settings` rows are **never** deleted as part of Stage M4 rollback (even if they match seeded keys). Re-running Stage M4 later uses idempotent `INSERT IGNORE`, preserving any retained or administrator-modified `system_settings` rows intact.
  - **Seeded Standard Versions Only:** Remove **only** the untouched migration `004` standard versions (`created_by_user_id IS NULL`) and **only** after verifying zero `assessment_standards_evaluations` rows reference them:
  ```sql
  -- 1. Guard check: must return 0 before removing seeded standard versions
  SELECT COUNT(*) AS referencing_evals
  FROM `assessment_standards_evaluations` e
  JOIN `water_quality_standard_versions` v ON v.id = e.standard_version_id
  WHERE (v.standard_code = 'NDWQS_2079' AND v.standard_version = '2079.1')
     OR (v.standard_code = 'WHO_GDWQ_4ED' AND v.standard_version = '4.0');

  -- 2. Targeted removal of migration-seeded standard versions inside a single DML transaction
  --    (ONLY if referencing_evals = 0; system_settings rows are NEVER deleted)
  START TRANSACTION;
  DELETE r FROM `water_quality_standard_rules` r
  JOIN `water_quality_standard_versions` v ON v.id = r.standard_version_id
  WHERE v.created_by_user_id IS NULL
    AND (
      (v.standard_code = 'NDWQS_2079' AND v.standard_version = '2079.1')
      OR (v.standard_code = 'WHO_GDWQ_4ED' AND v.standard_version = '4.0')
    );

  DELETE FROM `water_quality_standard_versions`
  WHERE `created_by_user_id` IS NULL
    AND (
      (`standard_code` = 'NDWQS_2079' AND `standard_version` = '2079.1')
      OR (`standard_code` = 'WHO_GDWQ_4ED' AND `standard_version` = '4.0')
    );
  COMMIT;
  ```
  - **Migration Tracking Rule for Stage M4:** Because `system_settings` rows seeded by Stage M4 are intentionally retained (never deleted), do **not** delete `schema_migrations` version `'004'` unless `system_settings` is also empty (`cnt = 0`); if `system_settings` rows remain, keep `'004'` recorded (or record the partial-rollback state in operational logs) and resolve via a **forward-fix migration** so `schema_migrations` never falsely claims Stage M4 was completely reverted.

- **Rollback Stage M3 (New Core Tables — ONLY When Every Existing Stage M3 Table Has `cnt = 0`):**  
  Execute **only** after Step A + Step B confirm that **every existing Stage M3 table — including `system_settings` — has `cnt = 0`**. If `system_settings` or any other Stage M3 table contains rows, **stop** and apply a forward-fix migration instead (never unconditionally drop a populated `system_settings` table). When all existing Stage M3 tables are confirmed empty, drop them in strict reverse FK dependency order:
  ```sql
  -- Execute ONLY if Step A + Step B confirmed cnt = 0 for EVERY existing Stage M3 table (including system_settings)
  DROP TABLE IF EXISTS
    `assessment_standards_evaluations`,
    `water_quality_standard_rules`,
    `water_quality_standard_versions`,
    `assessment_model_results`,
    `assessment_parameter_snapshots`,
    `assessments`,
    `activity_logs`,
    `system_settings`;
  ```
  - **Migration Tracking Rule for Stage M3:** Execute `DELETE FROM schema_migrations WHERE version = '003';` **only** after re-running Step A (`INFORMATION_SCHEMA.TABLES`) and confirming that **zero** of the eight Stage M3 tables remain. If rollback is blocked by existing rows (including `system_settings`), update `'003'` to `status = 'rollback_blocked'` with `details_json` listing the blocking tables/counts. If `DROP TABLE` stops partway leaving `1..7` tables present, update `'003'` to `status = 'rollback_partial'` with remaining tables in `details_json`. Never mark `'003'` as applied or rolled back while actual database state disagrees.

#### Stage M3 Migration-Tracking State Matrix & Reconciliation Rules

The migration runner **never** treats a missing `'003'` row as proof that zero Stage M3 tables exist; it always cross-checks `schema_migrations` against `INFORMATION_SCHEMA.TABLES` for all eight Stage M3 tables:

| Lifecycle State | `schema_migrations` (`version = '003'`) | Actual Stage M3 Tables in `INFORMATION_SCHEMA` | Required Runner / Operator Action |
|---|---|---|---|
| **1. Not started** | Row absent | `0` of `8` tables exist | Safe to begin Stage M3: write `status = 'in_progress'` first, then run DDL. |
| **2. In progress** | `status = 'in_progress'` | `0..8` tables exist | If an active run holds the lock, wait. If discovered stale after a crash, transition to `status = 'failed'` with discovered tables in `details_json` and halt for reconciliation. |
| **3. Completed & verified** | `status = 'applied'`, `applied_at IS NOT NULL` | `8` of `8` tables + FKs/`CHECK`s verified | Stage M3 complete; safe to proceed to Stage M4. (If `<8` tables exist while `status = 'applied'`, halt with schema-drift alert.) |
| **4. Failed partway through** | `status = 'failed'` *(or row absent while `1..8` tables exist — untracked drift)* | `1..8` tables exist | Halt automatic progression. Record/update `status = 'failed'` with `details_json` listing existing tables. Operator inspects existing tables via Step A + Step B, then either resolves the root cause and resumes idempotent Stage M3 completion or executes safety-gated rollback (only if all existing tables have `cnt = 0`). |
| **5. Rollback blocked by existing records** | `status = 'rollback_blocked'` | `1..8` tables exist (e.g., `system_settings` or any other table has `cnt > 0`) | **STOP rollback.** Never delete `system_settings` rows, never drop populated tables, and never delete `'003'`. Take a fresh backup and apply a **forward-fix migration**. |
| **6. Rollback partially completed** | `status = 'rollback_partial'` | `1..7` tables still exist | **STOP** and do not delete `'003'`. Inspect `error_message` and `details_json`, re-run Step A + Step B on remaining tables, and either finish dropping remaining empty tables or apply a forward-fix. |
| **7. Rollback completed** | Row `'003'` deleted **after** Step A confirms `0` of `8` tables remain | `0` of `8` tables exist | Stage M3 is cleanly reverted to State 1 (*Not started*); record completed rollback event in operational logs. |

- **Rollback Stage M2 (Additive Columns on `users` & `water_samples`):**  
  Verify no post-migration data relies on the added columns, then drop ONLY the newly added FKs, indexes, and columns (leaving all legacy columns, `ENUM` values, and redundant legacy indexes untouched):
  ```sql
  ALTER TABLE `water_samples`
    DROP FOREIGN KEY `fk_samples_updated_by`,
    DROP INDEX `idx_samples_user_archived`,
    DROP INDEX `idx_samples_collection_date`,
    DROP INDEX `idx_samples_updated_by`,
    DROP COLUMN `sample_name`,
    DROP COLUMN `collection_date`,
    DROP COLUMN `is_archived`,
    DROP COLUMN `archived_at`,
    DROP COLUMN `updated_by_user_id`,
    DROP COLUMN `updated_at`;

  ALTER TABLE `users`
    DROP FOREIGN KEY `fk_users_created_by`,
    DROP INDEX `idx_users_is_active`,
    DROP INDEX `idx_users_created_by`,
    DROP COLUMN `auth_version`,
    DROP COLUMN `last_login_at`,
    DROP COLUMN `password_changed_at`,
    DROP COLUMN `created_by_user_id`;

  DELETE FROM `schema_migrations` WHERE `version` = '002';
  ```

- **Rollback Stage M1 (`schema_migrations`):** `DROP TABLE IF EXISTS `schema_migrations`;`

---

## 15. Risks, Confirmed Decisions, Open Questions, and Unverified Assumptions

### 15.1 Key Technical Risks & Mitigations
1. **Cross-Origin Session Cookies in Local Dev (`localhost:5173` → `localhost:5000`):** Configure Vite's dev proxy (`/api → http://localhost:5000`) in Phase 3 so frontend and backend share one origin under `SameSite=Lax`.
2. **MariaDB `10.4.32` `ADD CONSTRAINT` Idempotency:** Guard every `ALTER TABLE ... ADD CONSTRAINT` in `migration_runner.py` with an explicit `INFORMATION_SCHEMA.TABLE_CONSTRAINTS` lookup.
3. **MariaDB DDL Implicit Commits:** Never assume multi-DDL scripts roll back automatically; enforce Stage M0 backup + per-stage checkpoints (`M1`–`M6`).
4. **Scientific Misinterpretation of Non-Comparable Parameters:** Keep `Solids`, `Trihalomethanes`, and `Organic_carbon` as `informational_only` (`is_directly_comparable = 0`) and emit the microbiological disclaimer separately.

### 15.2 Confirmed Decisions (Locked for Phase 2 Implementation)
All architectural review decisions are now **final**:
1. **Strict Assessor Ownership:** Assessors view and manage only their own `water_samples` and `assessments`; administrators access all records.
2. **Temporary `POST /api/predict` Compatibility:** Preserved temporarily for backward compatibility and existing tests; restricted before final redesigned release; new workflows use `POST /api/assessments`.
3. **Administrator-Only Legacy History:** `GET /api/history` and `GET /api/history/<id>` are `admin`-only in the redesigned application; legacy test compatibility is isolated strictly to `TestingConfig`.
4. **Retain `backend/database/` in Phase 2:** Do not remove during Phase 2; defer to a separate cleanup review.
5. **Preserve Legacy Redundant Indexes:** Leave `idx_users_email` and `idx_samples_code` untouched during Phase 2.
6. **Interactive Admin Bootstrap:** Use `backend/scripts/bootstrap_admin.py` with interactive password input; never seed a hardcoded password.
7. **Approved Logout & Session Invalidation Behavior:** Normal logout (`POST /api/auth/logout`) clears the current browser cookie; `all_sessions: true` invalidates all sessions via `users.auth_version`; password changes, account deactivation, and role changes always invalidate existing sessions via `users.auth_version`.
8. **Permanent Assessment Retention:** Historical assessments are retained permanently (no `DELETE /api/assessments/<id>` endpoint); only `assessments.notes` may be updated; child FKs use `ON DELETE RESTRICT`.

### 15.3 Remaining Unverified Technical Assumptions
All Phase 2 architectural decisions are resolved. The following technical assumptions will be verified during Phase 2 implementation (in a dedicated test database before touching `purity_db`):
1. **Production HTTPS Termination:** `SESSION_COOKIE_SECURE = True` requires HTTPS in production; whether the final academic demo/deployment runs over local HTTP (`localhost`) or behind an HTTPS reverse proxy will be confirmed at deployment time.
2. **MariaDB `10.4.32` `CHECK` & `JSON_VALID()` Behavior on Local XAMPP Build:** Verify exact enforcement of compound `CHECK` constraints (`chk_assessments_source_sample`, `chk_std_rules_mode_consistency`) and `JSON_VALID()` on the local XAMPP MariaDB `10.4.32` instance against a scratch test database prior to running migrations on `purity_db`.
3. **Dependencies on `backend/database/`:** Only `backend/app/` was confirmed to have zero imports of `backend/database/`; test files (such as `backend/tests/test_database.py`) will be audited in the separate future cleanup review.
