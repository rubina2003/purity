"""Configuration classes for Purity Flask API."""

import os
from pathlib import Path
from typing import List

# Project root: two levels up from backend/app/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Config:
    """Base application configuration."""

    SECRET_KEY: str = os.getenv("SECRET_KEY", "purity-dev-secret-key-bca-project-iii")
    TESTING: bool = False
    DEBUG: bool = False

    # CORS origins
    _cors_env: str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    CORS_ORIGINS: List[str] = [origin.strip() for origin in _cors_env.split(",") if origin.strip()]

    # ML Artifacts path
    _models_env: str = os.getenv("MODELS_DIR", "models/final")
    MODELS_DIR: Path = (
        Path(_models_env) if Path(_models_env).is_absolute() else PROJECT_ROOT / _models_env
    )

    # Database Configuration
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "3306"))
    DB_USER: str = os.getenv("DB_USER", "root")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_NAME: str = os.getenv("DB_NAME", "purity_db")
    DB_POOL_NAME: str = os.getenv("DB_POOL_NAME", "purity_pool")
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "5"))


class DevelopmentConfig(Config):
    """Development configuration."""

    DEBUG: bool = True


class TestingConfig(Config):
    """Testing configuration."""

    TESTING: bool = True
    DEBUG: bool = True


class ProductionConfig(Config):
    """Production configuration."""

    DEBUG: bool = False


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
