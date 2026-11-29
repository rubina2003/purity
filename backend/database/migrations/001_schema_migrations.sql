CREATE TABLE schema_migrations (
    version VARCHAR(32) NOT NULL,
    name VARCHAR(150) NOT NULL,
    checksum CHAR(64) NOT NULL,

    status ENUM(
        'in_progress',
        'applied',
        'failed',
        'rollback_blocked',
        'rollback_partial'
    ) NOT NULL DEFAULT 'in_progress',

    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    applied_at TIMESTAMP NULL DEFAULT NULL,
    updated_at TIMESTAMP NOT NULL
        DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,

    error_message TEXT NULL DEFAULT NULL,
    details_json LONGTEXT NULL DEFAULT NULL,

    PRIMARY KEY (version),

    CONSTRAINT chk_schema_migrations_details_json
        CHECK (
            details_json IS NULL
            OR JSON_VALID(details_json)
        )
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;
