"""Database connection manager and connection pooling for MySQL."""

from contextlib import contextmanager
import logging
import os
from threading import Lock
from typing import Any, Dict, Generator, Optional

import mysql.connector
from mysql.connector import Error as MySQLError
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

logger = logging.getLogger(__name__)


class DatabaseUnavailableError(Exception):
    """Raised when database connection cannot be established or pool is exhausted."""
    pass


class DatabaseConnectionManager:
    """Thread-safe connection pool manager for MySQL / MariaDB."""

    def __init__(self) -> None:
        self._lock: Lock = Lock()
        self._pool: Optional[MySQLConnectionPool] = None
        self._config: Dict[str, Any] = {}
        self._is_initialized: bool = False

    def initialize(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
        pool_name: Optional[str] = None,
        pool_size: Optional[int] = None,
        force_reinit: bool = False,
    ) -> bool:
        """Initialize connection pool using configuration or environment variables.

        Args:
            host: MySQL host (default: DB_HOST or 'localhost').
            port: MySQL port (default: DB_PORT or 3306).
            user: MySQL user (default: DB_USER or 'root').
            password: MySQL password (default: DB_PASSWORD or '').
            database: MySQL database name (default: DB_NAME or 'purity_db').
            pool_name: Pool identifier string.
            pool_size: Number of connections to keep in the pool.
            force_reinit: If True, closes previous pool and re-creates.

        Returns:
            True if pool created and tested successfully, False otherwise.
        """
        with self._lock:
            if self._is_initialized and self._pool is not None and not force_reinit:
                return True

            self._config = {
                "host": host or os.getenv("DB_HOST", "localhost"),
                "port": int(port or os.getenv("DB_PORT", 3306)),
                "user": user or os.getenv("DB_USER", "root"),
                "password": password if password is not None else os.getenv("DB_PASSWORD", ""),
                "database": database or os.getenv("DB_NAME", "purity_db"),
                "charset": "utf8mb4",
                "use_unicode": True,
                "autocommit": False,
            }
            p_name = pool_name or os.getenv("DB_POOL_NAME", "purity_pool")
            p_size = int(pool_size or os.getenv("DB_POOL_SIZE", 5))

            try:
                self._pool = MySQLConnectionPool(
                    pool_name=p_name,
                    pool_size=p_size,
                    **self._config,
                )
                # Test connection from pool
                conn = self._pool.get_connection()
                conn.close()
                self._is_initialized = True
                logger.info("MySQL connection pool '%s' initialized successfully.", p_name)
                return True
            except MySQLError as exc:
                self._is_initialized = False
                self._pool = None
                logger.warning("Could not initialize MySQL connection pool: %s", exc)
                return False

    @property
    def is_connected(self) -> bool:
        """Check if connection pool is active and database is reachable."""
        if not self._is_initialized or self._pool is None:
            return False
        try:
            conn = self._pool.get_connection()
            alive = conn.is_connected()
            conn.close()
            return bool(alive)
        except Exception:
            return False

    def get_connection(self) -> PooledMySQLConnection:
        """Obtain a short-lived connection from the pool.

        Raises:
            DatabaseUnavailableError: If pool is uninitialized or database is offline.
        """
        if not self._is_initialized or self._pool is None:
            # Attempt lazy initialization
            if not self.initialize():
                raise DatabaseUnavailableError(
                    "Database service is unavailable or connection pool is not initialized."
                )

        try:
            conn = self._pool.get_connection()
            return conn
        except MySQLError as exc:
            raise DatabaseUnavailableError(f"Failed to acquire database connection: {exc}") from exc

    def get_status(self) -> Dict[str, Any]:
        """Return connectivity and pool status dictionary for health endpoints."""
        connected = self.is_connected
        return {
            "database_type": "MySQL / MariaDB",
            "host": self._config.get("host", os.getenv("DB_HOST", "localhost")),
            "port": self._config.get("port", int(os.getenv("DB_PORT", 3306))),
            "database": self._config.get("database", os.getenv("DB_NAME", "purity_db")),
            "connected": connected,
            "pool_active": self._is_initialized and (self._pool is not None),
        }


# Global singleton instance
db_manager = DatabaseConnectionManager()


@contextmanager
def get_db_connection() -> Generator[PooledMySQLConnection, None, None]:
    """Context manager for acquiring a pooled connection with auto commit / rollback."""
    conn = db_manager.get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
