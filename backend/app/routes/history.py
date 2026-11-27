"""Prediction history assessment retrieval endpoints."""

import logging
from flask import Blueprint, jsonify, request

from backend.app.database.connection import DatabaseUnavailableError, db_manager
from backend.app.repositories.prediction_repository import (
    get_prediction_by_id,
    get_prediction_history,
)

logger = logging.getLogger(__name__)

history_bp = Blueprint("history", __name__)


@history_bp.route("/history", methods=["GET"])
def list_history():
    """Retrieve paginated water assessment history with all 9 input parameters and 3 model outputs.

    Query parameters:
        limit (int): Max records to return (1-100, default 50).
        offset (int): Starting record offset (default 0).
    """
    if not db_manager.is_connected:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "DATABASE_UNAVAILABLE",
                        "message": "Database service is offline or unavailable.",
                    },
                }
            ),
            503,
        )

    try:
        limit_param = request.args.get("limit", 50)
        offset_param = request.args.get("offset", 0)

        try:
            limit = max(1, min(100, int(limit_param)))
            offset = max(0, int(offset_param))
        except (ValueError, TypeError):
            return (
                jsonify(
                    {
                        "success": False,
                        "error": {
                            "code": "INVALID_QUERY_PARAMS",
                            "message": "'limit' and 'offset' must be valid integers.",
                        },
                    }
                ),
                400,
            )

        records, total = get_prediction_history(
            limit=limit,
            offset=offset,
        )

        return (
            jsonify(
                {
                    "success": True,
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "count": len(records),
                    "history": records,
                }
            ),
            200,
        )

    except DatabaseUnavailableError:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "DATABASE_UNAVAILABLE",
                        "message": "Database connection error.",
                    },
                }
            ),
            503,
        )
    except Exception as exc:
        logger.error("Error retrieving prediction history: %s", exc, exc_info=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "Failed to retrieve prediction history.",
                    },
                }
            ),
            500,
        )


@history_bp.route("/history/<int:record_id>", methods=["GET"])
def get_record_detail(record_id: int):
    """Retrieve detailed water quality measurements and predictions for an assessment record."""
    if not db_manager.is_connected:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "DATABASE_UNAVAILABLE",
                        "message": "Database service is offline or unavailable.",
                    },
                }
            ),
            503,
        )

    try:
        record = get_prediction_by_id(record_id)
        if record is None:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": {
                            "code": "RECORD_NOT_FOUND",
                            "message": f"Assessment record with ID {record_id} was not found.",
                        },
                    }
                ),
                404,
            )

        return jsonify({"success": True, "record": record}), 200

    except DatabaseUnavailableError:
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "DATABASE_UNAVAILABLE",
                        "message": "Database connection error.",
                    },
                }
            ),
            503,
        )
    except Exception as exc:
        logger.error("Error retrieving record %s: %s", record_id, exc, exc_info=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "Failed to retrieve assessment detail.",
                    },
                }
            ),
            500,
        )
