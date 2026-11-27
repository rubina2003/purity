"""Health check endpoint for Purity backend."""

from flask import Blueprint, jsonify

from backend.app.database.connection import db_manager
from backend.app.services.model_service import model_service

health_bp = Blueprint("health", __name__)


@health_bp.route("/health", methods=["GET"])
def health_check():
    """Report backend status, model service readiness, and database connectivity.

    Distinguishes model availability from database availability.

    Note: A healthy response signifies backend operational readiness only and
    does not imply or certify that any water sample is potable or safe to drink.
    """
    db_status = db_manager.get_status()

    if model_service.is_initialized:
        return (
            jsonify(
                {
                    "success": True,
                    "status": "healthy",
                    "backend": "operational",
                    "model_service": {
                        "initialized": True,
                        "models_loaded": {
                            "logistic_regression": True,
                            "svm": True,
                            "random_forest": True,
                        },
                    },
                    "database": db_status,
                }
            ),
            200,
        )

    return (
        jsonify(
            {
                "success": False,
                "status": "unhealthy",
                "backend": "operational",
                "model_service": {
                    "initialized": False,
                    "error": "Model service is not initialized or unavailable.",
                },
                "database": db_status,
            }
        ),
        503,
    )
