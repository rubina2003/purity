-- Purity: Water Quality Classification and Potability Prediction System
-- Tribhuvan University, BCA 8th Semester, Project III
-- Standalone Database Schema for MySQL / MariaDB (Phase 6.2)
-- Automatic initialization executes equivalent statements on application startup.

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
