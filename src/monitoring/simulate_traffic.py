from __future__ import annotations

import argparse
import logging
import time
from typing import Any

import httpx
import psycopg

from src.config import DEFAULT_CONFIG_PATH, Settings, get_settings
from src.serving.schemas import FraudApplicationRequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REQUEST_COLUMNS: list[str] = list(FraudApplicationRequest.model_fields.keys())


def fetch_production_records(
    settings: Settings,
    limit: int | None = None,
    reset_logs: bool = False,
) -> list[dict[str, Any]]:
    prod_months = settings.split.prod_months
    cols_sql = ", ".join(REQUEST_COLUMNS)
    query = f"""
        SELECT {cols_sql}
        FROM raw_applications
        WHERE month = ANY(%s)
        ORDER BY application_id ASC
    """
    params: list[Any] = [prod_months]
    if limit is not None:
        query += " LIMIT %s"
        params.append(limit)

    with psycopg.connect(settings.psycopg_url) as conn, conn.cursor() as cur:
        if reset_logs:
            logger.info("Resetting prediction_logs table (TRUNCATE RESTART IDENTITY)...")
            cur.execute("TRUNCATE TABLE prediction_logs RESTART IDENTITY;")
            conn.commit()

        logger.info(
            "Fetching production traffic rows from raw_applications for months=%s (limit=%s)",
            prod_months,
            limit,
        )
        cur.execute(query, params)
        rows = cur.fetchall()

    records = [dict(zip(REQUEST_COLUMNS, row, strict=True)) for row in rows]
    logger.info("Loaded %d production records to simulate", len(records))
    return records


def simulate_production_traffic(
    settings: Settings,
    api_url: str = "http://localhost:8000",
    batch_size: int = 500,
    limit: int | None = None,
    reset_logs: bool = False,
) -> dict[str, float | int]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    records = fetch_production_records(settings=settings, limit=limit, reset_logs=reset_logs)
    if not records:
        raise RuntimeError(
            f"No production records found in raw_applications for months={settings.split.prod_months}"
        )

    endpoint = f"{api_url.rstrip('/')}/predict/batch"
    total_records = len(records)
    total_batches = (total_records + batch_size - 1) // batch_size

    total_scored = 0
    total_alerts = 0
    batch_latencies_ms: list[float] = []

    logger.info(
        "Sending %d records in %d batches (batch_size=%d) to %s",
        total_records,
        total_batches,
        batch_size,
        endpoint,
    )

    with httpx.Client(timeout=60.0) as client:
        for batch_idx, start in enumerate(range(0, total_records, batch_size), start=1):
            batch = records[start : start + batch_size]
            t0 = time.perf_counter()
            response = client.post(endpoint, json={"records": batch})
            response.raise_for_status()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            batch_latencies_ms.append(latency_ms)

            body = response.json()
            predictions = body["predictions"]
            batch_scored = int(body["count"])
            batch_alerts = sum(int(p["is_fraud_pred"]) for p in predictions)

            total_scored += batch_scored
            total_alerts += batch_alerts

            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                logger.info(
                    "Batch %d/%d | scored=%d/%d | batch_alerts=%d | latency=%.1f ms",
                    batch_idx,
                    total_batches,
                    total_scored,
                    total_records,
                    batch_alerts,
                    latency_ms,
                )

    alert_rate_pct = (100.0 * total_alerts / total_scored) if total_scored > 0 else 0.0
    avg_latency_ms = (
        sum(batch_latencies_ms) / len(batch_latencies_ms) if batch_latencies_ms else 0.0
    )

    print("\n=== Production Traffic Simulation Summary ===")
    print(f"Target Endpoint      : {endpoint}")
    print(f"Total Records Scored : {total_scored}")
    print(f"Total Fraud Alerts   : {total_alerts}")
    print(f"Predicted Alert Rate : {alert_rate_pct:.2f}%")
    print(f"Total Batches        : {len(batch_latencies_ms)} (batch_size={batch_size})")
    print(f"Avg Latency / Batch  : {avg_latency_ms:.2f} ms")

    return {
        "total_scored": total_scored,
        "total_alerts": total_alerts,
        "alert_rate_pct": alert_rate_pct,
        "avg_latency_ms": avg_latency_ms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate Month 7 production traffic against the FastAPI /predict/batch endpoint."
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the running FastAPI service (e.g. http://localhost:8002).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Number of application records per /predict/batch request.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of production rows to send.",
    )
    parser.add_argument(
        "--reset-logs",
        action="store_true",
        help="Truncate prediction_logs before sending simulated traffic.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings(args.config)
    simulate_production_traffic(
        settings=settings,
        api_url=args.api_url,
        batch_size=args.batch_size,
        limit=args.limit,
        reset_logs=args.reset_logs,
    )


if __name__ == "__main__":
    main()
