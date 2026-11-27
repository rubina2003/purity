"""Model information endpoint for Purity backend."""

import logging
from flask import Blueprint, jsonify

from backend.app.services.model_service import (
    ModelServiceUnavailableError,
    model_service,
)

logger = logging.getLogger(__name__)

model_info_bp = Blueprint("model_info", __name__)


@model_info_bp.route("/models", methods=["GET"])
def get_models():
    """Return finalized model metadata, configuration, and feature schema.

    Exposes configuration and algorithm details without leaking internal
    weights, support vectors, decision trees, or filesystem paths.
    """
    if not model_service.is_initialized:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "MODEL_SERVICE_UNAVAILABLE",
                        "message": "Model service is not initialized or unavailable.",
                    },
                }
            ),
            503,
        )

    try:
        info = model_service.get_model_info()
        return (
            jsonify(
                {
                    "success": True,
                    "data": info,
                }
            ),
            200,
        )
    except ModelServiceUnavailableError:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "MODEL_SERVICE_UNAVAILABLE",
                        "message": "Model service is not initialized or unavailable.",
                    },
                }
            ),
            503,
        )
    except Exception as exc:
        logger.error("Error retrieving model information: %s", exc, exc_info=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "Failed to retrieve model information.",
                    },
                }
            ),
            500,
        )
