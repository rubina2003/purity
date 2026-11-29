-- 1. Immutable Water Quality Standard Versions (header)
CREATE TABLE `water_quality_standard_versions` (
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

-- 2. Parent Assessments table (permanently retained; no application delete endpoint)
CREATE TABLE `assessments` (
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

-- 3. Immutable Water Quality Standard Rules (per-parameter definitions for a version)
CREATE TABLE `water_quality_standard_rules` (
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

-- 4. Immutable Full-Precision Parameter Snapshots (strictly 1-to-1 with assessments)
CREATE TABLE `assessment_parameter_snapshots` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_id` BIGINT NOT NULL,
  `sample_code_snapshot` VARCHAR(50) NULL DEFAULT NULL,
  `location_name_snapshot` VARCHAR(150) NULL DEFAULT NULL,
  `source_type_snapshot` VARCHAR(50) NULL DEFAULT NULL,

  `ph` DOUBLE NULL DEFAULT NULL,
  `hardness` DOUBLE NULL DEFAULT NULL,
  `solids` DOUBLE NULL DEFAULT NULL,
  `chloramines` DOUBLE NULL DEFAULT NULL,
  `sulfate` DOUBLE NULL DEFAULT NULL,
  `conductivity` DOUBLE NULL DEFAULT NULL,
  `organic_carbon` DOUBLE NULL DEFAULT NULL,
  `trihalomethanes` DOUBLE NULL DEFAULT NULL,
  `turbidity` DOUBLE NULL DEFAULT NULL,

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
CREATE TABLE `assessment_model_results` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `assessment_id` BIGINT NOT NULL,
  `model_key` ENUM('logistic_regression', 'svm', 'random_forest') NOT NULL,
  `candidate_id` VARCHAR(40) NOT NULL,
  `model_role` VARCHAR(30) NOT NULL,
  `model_release_version` VARCHAR(40) NOT NULL,
  `model_artifact_sha256` CHAR(64) NOT NULL,
  `is_primary_model` TINYINT(1) NOT NULL DEFAULT 0,

  `predicted_class` TINYINT NOT NULL,
  `predicted_label` VARCHAR(20) NOT NULL,

  `score_type` VARCHAR(60) NOT NULL,
  `score_value` DOUBLE NOT NULL,
  `threshold_applied` DOUBLE NOT NULL,
  `scoring_mode` VARCHAR(40) NOT NULL,
  `calibration_status` VARCHAR(40) NOT NULL,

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

-- 6. Immutable Assessment Standards Evaluations
CREATE TABLE `assessment_standards_evaluations` (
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

-- 7. Append-Only Activity / Audit Logs
CREATE TABLE `activity_logs` (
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

-- 8. Application System Settings (Non-Secret Operational Config Only)
CREATE TABLE `system_settings` (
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
