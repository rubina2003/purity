"""Automatic MySQL database and schema initializer for Purity.

Executes on application startup to ensure the configured database and
required tables exist without manual phpMyAdmin creation or SQL execution.
Safe, idempotent, and non-destructive.
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional

import mysql.connector
from mysql.connector import Error as MySQLError

logger = logging.getLogger(__name__)

# Canonical schema DDL for required tables
TABLE_SCHEMAS = {
    "prediction_history": """
        CREATE TABLE IF NOT EXISTS `prediction_history` (
          `id` INT AUTO_INCREMENT PRIMARY KEY,
          `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

          -- Canonical nine physicochemical parameters (nullable)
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
    """,
}


def _validate_identifier(name: str) -> bool:
    """Ensure database identifier contains only alphanumeric and underscore characters."""
    return bool(re.match(r"^[a-zA-Z0-9_]+$", name))


def initialize_database(
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None,
) -> Dict[str, Any]:
    """Automatically connect to MySQL server, create database if missing, and create missing tables.

    Workflow:
    1. Connect to MySQL server without selecting any database initially.
    2. Check whether target database exists.
    3. If missing, create database with utf8mb4 encoding.
    4. Select target database.
    5. Check existing tables and create missing tables using CREATE TABLE IF NOT EXISTS.
    6. Verify final table readiness.

    Args:
        host: MySQL hostname (defaults to DB_HOST or 'localhost').
        port: MySQL port (defaults to DB_PORT or 3306).
        user: MySQL user (defaults to DB_USER or 'root').
        password: MySQL password (defaults to DB_PASSWORD or '').
        database: Database name (defaults to DB_NAME or 'purity_db').

    Returns:
        Dictionary detailing initialization outcome, created status, and table verification.
    """
    db_host = host or os.getenv("DB_HOST", "localhost")
    db_port = int(port or os.getenv("DB_PORT", 3306))
    db_user = user or os.getenv("DB_USER", "root")
    db_pass = password if password is not None else os.getenv("DB_PASSWORD", "")
    db_name = database or os.getenv("DB_NAME", "purity_db")

    if not _validate_identifier(db_name):
        msg = f"Invalid database name '{db_name}'. Must contain only letters, numbers, and underscores."
        logger.error(msg)
        return {"success": False, "error_type": "INVALID_DB_NAME", "message": msg}

    server_conn = None
    try:
        # Step 1: Connect to server without selecting a database
        server_conn = mysql.connector.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_pass,
            autocommit=True,
        )
        cursor = server_conn.cursor()

        # Step 2: Check whether database exists
        cursor.execute("SHOW DATABASES LIKE %s;", (db_name,))
        db_exists = cursor.fetchone() is not None
        database_created = False

        # Step 3: If not exists, create it
        if not db_exists:
            try:
                cursor.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
                )
                database_created = True
                logger.info("Database '%s' created successfully.", db_name)
            except MySQLError as exc:
                if exc.errno == 1044:  # ER_DBACCESS_DENIED_ERROR
                    msg = (
                        f"User '{db_user}' does not have permission to create database '{db_name}' "
                        f"on MySQL server at {db_host}:{db_port}."
                    )
                    logger.error(msg)
                    return {"success": False, "error_type": "INSUFFICIENT_PERMISSIONS", "message": msg}
                raise

        # Step 4: Select target database
        cursor.execute(f"USE `{db_name}`;")

        # Step 5 & 6: Check existing tables and create missing ones
        cursor.execute("SHOW TABLES;")
        existing_tables = {row[0].lower() for row in cursor.fetchall()}

        created_tables: List[str] = []
        for table_name, ddl in TABLE_SCHEMAS.items():
            if table_name.lower() not in existing_tables:
                cursor.execute(ddl)
                created_tables.append(table_name)
                logger.info("Table '%s' created in database '%s'.", table_name, db_name)

        # Step 7: Verify final table structure
        cursor.execute("SHOW TABLES;")
        final_tables = [row[0] for row in cursor.fetchall()]

        cursor.close()
        server_conn.close()

        logger.info(
            "Database '%s' initialization complete. Tables available: %s",
            db_name,
            final_tables,
        )
        return {
            "success": True,
            "database": db_name,
            "database_created": database_created,
            "created_tables": created_tables,
            "tables_verified": final_tables,
            "message": "Database and required tables initialized successfully.",
        }

    except MySQLError as exc:
        if server_conn and server_conn.is_connected():
            server_conn.close()

        # Error classification
        if exc.errno in (2003, 2002, 1042):  # Connection / Host unreachable
            msg = f"MySQL server at {db_host}:{db_port} is offline or unreachable."
            logger.warning(msg)
            return {"success": False, "error_type": "SERVER_UNAVAILABLE", "message": msg}
        elif exc.errno == 1045:  # Access denied
            msg = f"Access denied for user '{db_user}' on MySQL server at {db_host}:{db_port}."
            logger.warning(msg)
            return {"success": False, "error_type": "ACCESS_DENIED", "message": msg}
        elif exc.errno == 1044:  # Database permission denied
            msg = f"User '{db_user}' does not have permissions for database '{db_name}'."
            logger.error(msg)
            return {"success": False, "error_type": "INSUFFICIENT_PERMISSIONS", "message": msg}
        else:
            msg = f"MySQL error during database initialization: {exc.msg} (errno={exc.errno})"
            logger.error(msg)
            return {"success": False, "error_type": "MYSQL_ERROR", "message": msg}

    except Exception as exc:
        if server_conn and server_conn.is_connected():
            server_conn.close()
        msg = f"Unexpected error during database initialization: {exc}"
        logger.error(msg, exc_info=True)
        return {"success": False, "error_type": "UNEXPECTED_ERROR", "message": msg}
