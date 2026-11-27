"""Flask Application Factory for Purity backend."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from flask import Flask, jsonify
from flask_cors import CORS

from backend.app.config import config_by_name
from backend.app.database.connection import db_manager
from backend.app.routes import api_bp
from backend.app.services.model_service import model_service

# Load environment variables from .env if present
env_path = Path(__file__).resolve().parents[1] / ".env"
if env_path.exists():
    load_dotenv(env_path)


def create_app(
    config_name: Optional[str] = None,
    init_models: bool = True,
    init_db: bool = True,
) -> Flask:
    """Create, configure, and initialize the Flask application instance.

    Args:
        config_name: Configuration key ('development', 'testing', 'production').
                     Defaults to FLASK_ENV environment variable or 'development'.
        init_models: If True, automatically initializes the ModelService singleton
                     using the configured models directory.
        init_db: If True, automatically initializes the MySQL database and tables
                 using the configured database settings.

    Returns:
        Configured Flask application instance.
    """
    if config_name is None:
        config_name = os.getenv("FLASK_ENV", "development").lower()

    config_class = config_by_name.get(config_name, config_by_name["default"])

    app = Flask(__name__)
    app.config.from_object(config_class)

    # Configure CORS for allowed origins (defaults to Vite React dev server)
    CORS(
        app,
        resources={r"/api/*": {"origins": app.config.get("CORS_ORIGINS", [])}},
        supports_credentials=False,
    )

    # Register blueprints
    app.register_blueprint(api_bp)

    # Register standardized error handlers
    @app.errorhandler(400)
    def handle_bad_request(exc):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "BAD_REQUEST",
                        "message": "The request could not be processed due to invalid syntax or structure.",
                    },
                }
            ),
            400,
        )

    @app.errorhandler(404)
    def handle_not_found(exc):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "NOT_FOUND",
                        "message": "The requested resource was not found on this server.",
                    },
                }
            ),
            404,
        )

    @app.errorhandler(405)
    def handle_method_not_allowed(exc):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "METHOD_NOT_ALLOWED",
                        "message": "The HTTP method is not allowed for the requested endpoint.",
                    },
                }
            ),
            405,
        )

    @app.errorhandler(500)
    def handle_internal_server_error(exc):
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "An unexpected internal server error occurred.",
                    },
                }
            ),
            500,
        )

    # Initialize model service
    if init_models:
        models_dir = app.config.get("MODELS_DIR")
        model_service.initialize(models_dir=models_dir, raise_on_error=False)

    app.model_service = model_service  # type: ignore[attr-defined]

    # Automatic MySQL database and schema initialization (safe, idempotent)
    if init_db:
        from backend.app.database.initializer import initialize_database

        init_result = initialize_database(
            host=app.config.get("DB_HOST"),
            port=app.config.get("DB_PORT"),
            user=app.config.get("DB_USER"),
            password=app.config.get("DB_PASSWORD"),
            database=app.config.get("DB_NAME"),
        )
        app.db_init_result = init_result

        if init_result.get("success"):
            db_manager.initialize(
                host=app.config.get("DB_HOST"),
                port=app.config.get("DB_PORT"),
                user=app.config.get("DB_USER"),
                password=app.config.get("DB_PASSWORD"),
                database=app.config.get("DB_NAME"),
                pool_name=app.config.get("DB_POOL_NAME"),
                pool_size=app.config.get("DB_POOL_SIZE"),
            )

    app.db_manager = db_manager  # type: ignore[attr-defined]

    return app
