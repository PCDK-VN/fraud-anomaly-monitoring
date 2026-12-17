from __future__ import annotations

import argparse
import io
import logging
import time
from pathlib import Path

import pandas as pd
import psycopg

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Settings, get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

CREATE_TABLES_SQL_PATH = PROJECT_ROOT / "sql" / "01_create_tables.sql"
COPY_CHUNK_SIZE = 50_000


def load_and_sample_csv(
    csv_path: Path,
    time_col: str,
    target_col: str,
    sample_frac: float,
    random_state: int,
    full: bool = False,
) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {csv_path}")

    logger.info("Reading raw CSV from %s", csv_path)
    df = pd.read_csv(csv_path)
    total_raw_rows = len(df)
    logger.info("Loaded %d raw rows with %d columns", total_raw_rows, df.shape[1])

    if not full and sample_frac < 1.0:
        logger.info(
            "Applying stratified sampling by (%s, %s) with frac=%.4f, random_state=%d",
            time_col,
            target_col,
            sample_frac,
            random_state,
        )
        df = (
            df.groupby([time_col, target_col], group_keys=False)
            .sample(frac=sample_frac, random_state=random_state)
            .reset_index(drop=True)
        )
        logger.info("Sampled dataset size: %d rows (%.1f%%)", len(df), 100.0 * len(df) / total_raw_rows)
    else:
        logger.info("Full ingestion enabled; keeping all %d rows", total_raw_rows)

    return df


def ingest_to_postgres(settings: Settings, full: bool = False) -> int:
    start_time = time.perf_counter()
    raw_csv_path = settings.data.resolve_raw_path()
    df = load_and_sample_csv(
        csv_path=raw_csv_path,
        time_col=settings.data.time_col,
        target_col=settings.data.target_col,
        sample_frac=settings.data.sample_frac,
        random_state=settings.data.random_state,
        full=full,
    )

    create_tables_sql = CREATE_TABLES_SQL_PATH.read_text(encoding="utf-8")
    columns = list(df.columns)
    columns_sql = ", ".join(columns)
    copy_sql = f"COPY raw_applications ({columns_sql}) FROM STDIN WITH (FORMAT CSV)"

    logger.info(
        "Connecting to PostgreSQL at %s:%s/%s",
        settings.env.postgres_host,
        settings.env.postgres_port,
        settings.env.postgres_db,
    )
    with psycopg.connect(settings.psycopg_url) as conn:
        with conn.cursor() as cur:
            logger.info("Executing %s", CREATE_TABLES_SQL_PATH.name)
            cur.execute(create_tables_sql)

            logger.info("Truncating raw_applications for idempotent reload")
            cur.execute("TRUNCATE TABLE raw_applications RESTART IDENTITY;")

            logger.info("Bulk loading %d rows via psycopg COPY...", len(df))
            with cur.copy(copy_sql) as copy:
                for start in range(0, len(df), COPY_CHUNK_SIZE):
                    chunk = df.iloc[start : start + COPY_CHUNK_SIZE]
                    buffer = io.StringIO()
                    chunk.to_csv(buffer, index=False, header=False)
                    copy.write(buffer.getvalue())

        conn.commit()

    elapsed = time.perf_counter() - start_time
    logger.info("Successfully loaded %d rows into raw_applications in %.2fs", len(df), elapsed)
    return len(df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Bank Account Fraud CSV data into PostgreSQL."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Load all rows from raw CSV instead of applying sample_frac from config.yaml.",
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
    ingest_to_postgres(settings=settings, full=args.full)


if __name__ == "__main__":
    main()
