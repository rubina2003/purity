"""Prediction endpoint for water potability classification with automatic database persistence."""

import logging
from flask import Blueprint, jsonify, request

from backend.app.database.connection import db_manager
from backend.app.repositories.prediction_repository import save_prediction
from backend.app.services.model_service import (
    ModelServiceUnavailableError,
    model_service,
)
from backend.app.utils.validation import validate_prediction_input

logger = logging.getLogger(__name__)

prediction_bp = Blueprint("prediction", __name__)


@prediction_bp.route("/predict", methods=["POST"])
def predict():
    """Accept 9 water quality features and return predictions from all 3 finalized models.

    Automatically persists assessment input features and model outputs to the
    prediction_history database table if database connectivity is available.

    Expected request body:
    {
      "features": {
        "ph": 7.2,
        "Hardness": 180.0,
        "Solids": 12000.0,
        "Chloramines": 7.0,
        "Sulfate": 300.0,
        "Conductivity": 400.0,
        "Organic_carbon": 12.0,
        "Trihalomethanes": 65.0,
        "Turbidity": 3.5
      }
    }
    """
    # 1. Parse JSON body safely
    data = request.get_json(silent=True)
    if data is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INVALID_JSON_BODY",
                        "message": "Request body must be a valid JSON object.",
                    },
                }
            ),
            400,
        )

    # 2. Validate against 9-feature canonical contract
    df, val_error = validate_prediction_input(data)
    if val_error is not None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": val_error,
                }
            ),
            400,
        )

    # 3. Check model service readiness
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

    # 4. Execute inference
    try:
        results = model_service.predict(df)

        # 5. Persist to database automatically after successful inference
        history_saved = False
        history_id = None
        artifact_version = model_service.get_model_info().get("manifest_version", "1.0.0")

        if db_manager.is_connected:
            try:
                history_id = save_prediction(
                    features=data["features"],
                    results=results,
                    model_version=artifact_version,
                )
                history_saved = True
            except Exception as db_exc:
                logger.warning("Could not persist prediction to database: %s", db_exc)

        response_payload = {
            "success": True,
            "results": results,
            "history_saved": history_saved,
        }
        if history_saved and history_id is not None:
            response_payload["history_id"] = history_id

        return jsonify(response_payload), 200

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
        logger.error("Inference execution failure: %s", exc, exc_info=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INFERENCE_ERROR",
                        "message": "An error occurred during model inference.",
                    },
                }
            ),
            500,
        )
