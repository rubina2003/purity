"""API Blueprint aggregating all route modules under /api prefix."""

from flask import Blueprint

from backend.app.routes.health import health_bp
from backend.app.routes.history import history_bp
from backend.app.routes.model_info import model_info_bp
from backend.app.routes.prediction import prediction_bp

api_bp = Blueprint("api", __name__, url_prefix="/api")

# Register child blueprints on api_bp
api_bp.register_blueprint(health_bp)
api_bp.register_blueprint(prediction_bp)
api_bp.register_blueprint(model_info_bp)
api_bp.register_blueprint(history_bp)

__all__ = ["api_bp"]
