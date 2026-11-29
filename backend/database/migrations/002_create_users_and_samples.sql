CREATE TABLE users (
    id INT AUTO_INCREMENT NOT NULL,
    username VARCHAR(50) NOT NULL,
    email VARCHAR(100) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(100) NULL DEFAULT NULL,
    role ENUM('user', 'assessor', 'admin') NOT NULL DEFAULT 'user',
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    auth_version INT UNSIGNED NOT NULL DEFAULT 1,
    last_login_at TIMESTAMP NULL DEFAULT NULL,
    password_changed_at TIMESTAMP NULL DEFAULT NULL,
    created_by_user_id INT NULL DEFAULT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL
        DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    UNIQUE KEY uq_users_username (username),
    UNIQUE KEY uq_users_email (email),
    INDEX idx_users_role (role),
    INDEX idx_users_is_active (is_active),
    INDEX idx_users_created_by (created_by_user_id),

    CONSTRAINT fk_users_created_by
        FOREIGN KEY (created_by_user_id) REFERENCES users (id)
        ON DELETE SET NULL
        ON UPDATE CASCADE
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;

CREATE TABLE water_samples (
    id INT AUTO_INCREMENT NOT NULL,
    sample_code VARCHAR(50) NOT NULL,
    sample_name VARCHAR(150) NULL DEFAULT NULL,
    user_id INT NULL DEFAULT NULL,
    location_name VARCHAR(150) NULL DEFAULT NULL,
    source_type VARCHAR(50) NULL DEFAULT NULL,
    collection_date DATE NULL DEFAULT NULL,

    ph DECIMAL(8, 4) NULL DEFAULT NULL,
    hardness DECIMAL(10, 4) NULL DEFAULT NULL,
    solids DECIMAL(12, 4) NULL DEFAULT NULL,
    chloramines DECIMAL(10, 4) NULL DEFAULT NULL,
    sulfate DECIMAL(10, 4) NULL DEFAULT NULL,
    conductivity DECIMAL(10, 4) NULL DEFAULT NULL,
    organic_carbon DECIMAL(10, 4) NULL DEFAULT NULL,
    trihalomethanes DECIMAL(10, 4) NULL DEFAULT NULL,
    turbidity DECIMAL(10, 4) NULL DEFAULT NULL,

    notes TEXT NULL DEFAULT NULL,
    is_archived TINYINT(1) NOT NULL DEFAULT 0,
    archived_at TIMESTAMP NULL DEFAULT NULL,
    updated_by_user_id INT NULL DEFAULT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL
        DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    UNIQUE KEY uq_samples_code (sample_code),
    INDEX idx_samples_created (created_at),
    INDEX idx_samples_source (source_type),
    INDEX idx_samples_user_archived (user_id, is_archived),
    INDEX idx_samples_collection_date (collection_date),
    INDEX idx_samples_updated_by (updated_by_user_id),

    CONSTRAINT fk_samples_user
        FOREIGN KEY (user_id) REFERENCES users (id)
        ON DELETE SET NULL
        ON UPDATE CASCADE,
    CONSTRAINT fk_samples_updated_by
        FOREIGN KEY (updated_by_user_id) REFERENCES users (id)
        ON DELETE SET NULL
        ON UPDATE CASCADE
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;
