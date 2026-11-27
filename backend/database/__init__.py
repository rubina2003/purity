"""Database package for Purity backend."""

from backend.app.database.connection import (
    DatabaseConnectionManager,
    DatabaseUnavailableError,
    db_manager,
    get_db_connection,
)
from backend.app.database.initializer import initialize_database
from backend.app.repositories.prediction_repository import (
    get_prediction_by_id,
    get_prediction_history,
    save_prediction,
)

__all__ = [
    "DatabaseConnectionManager",
    "DatabaseUnavailableError",
    "db_manager",
    "get_db_connection",
    "initialize_database",
    "save_prediction",
    "get_prediction_history",
    "get_prediction_by_id",
]
