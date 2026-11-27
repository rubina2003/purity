"""Backward-compatible proxy to backend.app.database.connection."""

from backend.app.database.connection import (
    DatabaseConnectionManager,
    DatabaseUnavailableError,
    db_manager,
    get_db_connection,
)

__all__ = [
    "DatabaseConnectionManager",
    "DatabaseUnavailableError",
    "db_manager",
    "get_db_connection",
]

