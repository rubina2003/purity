"""Standalone CLI utility for initializing the Purity database.

Usage:
    python backend/database/init_db.py
"""

import os
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database.initializer import initialize_database

if __name__ == "__main__":
    h = os.getenv("DB_HOST", "localhost")
    p = int(os.getenv("DB_PORT", 3306))
    u = os.getenv("DB_USER", "root")
    pw = os.getenv("DB_PASSWORD", "")
    db = os.getenv("DB_NAME", "purity_db")

    print(f"Executing manual database initialization for '{db}' on {h}:{p}...")
    result = initialize_database(host=h, port=p, user=u, password=pw, database=db)

    if result.get("success"):
        print("Success:", result.get("message"))
        print("Verified tables:", result.get("tables_verified"))
        sys.exit(0)
    else:
        print("Initialization failed:", result.get("message"))
        sys.exit(1)

