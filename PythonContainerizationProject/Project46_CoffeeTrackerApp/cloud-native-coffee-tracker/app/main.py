import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, status
from prometheus_client import Counter, Summary
from prometheus_fastapi_instrumentator import Instrumentator

from database import get_connection, init_db
from models import CoffeeCreate, CoffeeResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("coffee-tracker.api")

# --- Custom Prometheus Business Metrics ---
COFFEE_LOGS_CREATED = Counter(
    name="coffee_logs_created_total",
    documentation="Total number of coffee tastings logged, labeled by brew method and roastery",
    labelnames=["brew_method", "roastery"],
)

COFFEE_RATING_SUMMARY = Summary(
    name="coffee_rating_score",
    documentation="Distribution and average of coffee tasting ratings (1 to 5)",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs database initialization safely before accepting HTTP traffic."""
    init_db()
    yield


app = FastAPI(
    title="Cloud-Native Coffee Tracker API",
    description="Zero-to-GitOps learning application running on Fedora, Minikube, Crossplane, and ArgoCD.",
    version="1.0.0",
    lifespan=lifespan,
)

# Automatically instruments all FastAPI routes and exposes /metrics
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics", "/healthz"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/health", tags=["Operations"])
def health_check():
    """
    Kubernetes Liveness & Readiness Probe endpoint.
    Verifies both that the Python process is alive and PostgreSQL responds to SELECT 1.
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return {"status": "healthy", "database": "connected"}
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable",
        )


@app.get("/", tags=["General"])
def root():
    """Welcome endpoint providing quick navigation links."""
    return {
        "application": "Cloud-Native Coffee Tracker",
        "version": "1.0.0",
        "docs_url": "/docs",
        "metrics_url": "/metrics",
        "health_url": "/healthz",
    }


@app.post(
    "/coffees",
    response_model=CoffeeResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Coffee Logs"],
)
def create_coffee_log(entry: CoffeeCreate):
    """Inserts a new coffee tasting into PostgreSQL and increments Prometheus metrics."""
    insert_sql = """
        INSERT INTO coffee_logs (bean_name, roastery, origin_country, brew_method, rating, tasting_notes)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    insert_sql,
                    (
                        entry.bean_name,
                        entry.roastery,
                        entry.origin_country,
                        entry.brew_method,
                        entry.rating,
                        entry.tasting_notes,
                    ),
                )
                new_row = cur.fetchone()
            conn.commit()

        # Update custom Prometheus metrics
        COFFEE_LOGS_CREATED.labels(
            brew_method=entry.brew_method,
            roastery=entry.roastery,
        ).inc()
        COFFEE_RATING_SUMMARY.observe(entry.rating)

        logger.info(f"Logged coffee '{entry.bean_name}' ({entry.brew_method}) - Rating: {entry.rating}/5")
        return new_row

    except Exception as exc:
        logger.error(f"Failed to insert coffee log: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist coffee tasting in PostgreSQL.",
        )


@app.get("/coffees", response_model=List[CoffeeResponse], tags=["Coffee Logs"])
def list_coffee_logs(limit: int = 50):
    """Retrieves the most recent coffee tastings ordered by creation timestamp."""
    select_sql = """
        SELECT id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at
        FROM coffee_logs
        ORDER BY created_at DESC
        LIMIT %s;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(select_sql, (limit,))
                rows = cur.fetchall()
        return rows
    except Exception as exc:
        logger.error(f"Failed to fetch coffee logs: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve coffee tastings from PostgreSQL.",
        )


@app.get("/coffees/stats", tags=["Analytics"])
def coffee_statistics():
    """Aggregates tasting statistics directly in PostgreSQL via SQL GROUP BY."""
    stats_sql = """
        SELECT
            brew_method,
            COUNT(*) AS total_brews,
            ROUND(AVG(rating)::numeric, 2) AS average_rating
        FROM coffee_logs
        GROUP BY brew_method
        ORDER BY total_brews DESC;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(stats_sql)
                breakdown = cur.fetchall()
        return {"brew_method_breakdown": breakdown}
    except Exception as exc:
        logger.error(f"Failed to calculate statistics: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to calculate coffee statistics.",
        )