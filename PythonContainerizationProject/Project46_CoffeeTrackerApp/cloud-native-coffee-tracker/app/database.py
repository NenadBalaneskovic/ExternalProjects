import os
import time
import logging
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger("coffee-tracker.db")


def get_db_config() -> dict:
    """Reads PostgreSQL connection settings from Kubernetes-injected environment variables."""
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "dbname": os.getenv("DB_NAME", "coffee_db"),
        "user": os.getenv("DB_USER", "coffee_user"),
        "password": os.getenv("DB_PASSWORD", "localdevpassword"),
    }


def get_connection():
    """Creates a new PostgreSQL connection returning rows as Python dictionaries."""
    config = get_db_config()
    return psycopg2.connect(**config, cursor_factory=RealDictCursor)


def init_db(max_retries: int = 10, retry_delay: int = 3) -> None:
    """
    Initializes the coffee_logs table on application startup.
    Includes a retry loop because in Kubernetes, the Python pod may start
    a few seconds before Crossplane finishes provisioning PostgreSQL.
    """
    ddl_query = """
    CREATE TABLE IF NOT EXISTS coffee_logs (
        id SERIAL PRIMARY KEY,
        bean_name VARCHAR(120) NOT NULL,
        roastery VARCHAR(120) NOT NULL,
        origin_country VARCHAR(80) DEFAULT 'Unknown',
        brew_method VARCHAR(60) NOT NULL,
        rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
        tasting_notes TEXT,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_coffee_logs_brew_method ON coffee_logs(brew_method);
    """

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Connecting to PostgreSQL (attempt {attempt}/{max_retries})...")
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl_query)
                conn.commit()
            logger.info("Database schema verified and ready.")
            return
        except psycopg2.OperationalError as exc:
            logger.warning(f"PostgreSQL not ready yet: {exc}. Retrying in {retry_delay}s...")
            time.sleep(retry_delay)

    raise RuntimeError("Could not connect to PostgreSQL after maximum retries.")