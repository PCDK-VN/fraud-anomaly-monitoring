from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import psycopg

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Settings, get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

QUALITY_CHECKS_SQL_PATH = PROJECT_ROOT / "sql" / "02_data_quality_checks.sql"
FEATURE_VIEWS_SQL_PATH = PROJECT_ROOT / "sql" / "03_feature_views.sql"


def split_sql_statements(sql_text: str) -> list[tuple[str, str]]:
    """Split a SQL script into (title, statement) tuples, ignoring empty/comment-only parts."""
    statements: list[tuple[str, str]] = []
    for raw_block in sql_text.split(";"):
        lines = [line.strip() for line in raw_block.strip().splitlines() if line.strip()]
        if not lines:
            continue

        non_comment_lines = [line for line in lines if not line.startswith("--")]
        if not non_comment_lines:
            continue

        comment_lines = [line.lstrip("-").strip() for line in lines if line.startswith("--")]
        title = comment_lines[-1] if comment_lines else "SQL Audit Query"
        statements.append((title, "\n".join(non_comment_lines)))
    return statements


def format_table(headers: list[str], rows: list[tuple[Any, ...]]) -> str:
    str_rows = [[str(cell) if cell is not None else "NULL" for cell in row] for row in rows]
    widths = [
        max(len(header), *(len(row[idx]) for row in str_rows)) if str_rows else len(header)
        for idx, header in enumerate(headers)
    ]

    separator = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)) + " |"
    data_lines = [
        "| " + " | ".join(val.ljust(w) for val, w in zip(row, widths, strict=True)) + " |"
        for row in str_rows
    ]
    return "\n".join([separator, header_line, separator, *data_lines, separator])


def run_quality_and_views(
    settings: Settings,
    quality_sql_path: Path = QUALITY_CHECKS_SQL_PATH,
    feature_views_sql_path: Path = FEATURE_VIEWS_SQL_PATH,
) -> None:
    expected_months = settings.split.all_months
    audit_statements = split_sql_statements(quality_sql_path.read_text(encoding="utf-8"))
    feature_view_sql = feature_views_sql_path.read_text(encoding="utf-8")

    with psycopg.connect(settings.psycopg_url) as conn:
        with conn.cursor() as cur:
            # 1. Execute and display all audit queries
            for idx, (title, stmt) in enumerate(audit_statements, start=1):
                cur.execute(stmt)
                if cur.description is None:
                    continue
                headers = [col.name for col in cur.description]
                rows = cur.fetchall()
                print(f"\n=== Audit Check {idx}: {title} ===")
                print(format_table(headers, rows))

            # 2. Fail-fast integrity assertions
            cur.execute("SELECT COUNT(*) FROM raw_applications;")
            total_rows = int(cur.fetchone()[0])
            if total_rows <= 0:
                raise AssertionError("Fail-fast: raw_applications table is empty.")

            cur.execute("SELECT DISTINCT month FROM raw_applications ORDER BY month;")
            observed_months = [int(row[0]) for row in cur.fetchall()]
            missing_months = sorted(set(expected_months) - set(observed_months))
            if missing_months:
                raise AssertionError(
                    f"Fail-fast: missing expected months {missing_months}. "
                    f"Observed months: {observed_months}"
                )

            cur.execute(
                """
                SELECT COUNT(*)
                FROM raw_applications
                WHERE fraud_bool IS NULL OR fraud_bool NOT IN (0, 1);
                """
            )
            invalid_target_count = int(cur.fetchone()[0])
            if invalid_target_count > 0:
                raise AssertionError(
                    f"Fail-fast: found {invalid_target_count} rows with fraud_bool outside {{0, 1}}."
                )

            logger.info(
                "All data quality assertions passed: total_rows=%d, months=%s",
                total_rows,
                observed_months,
            )

            # 3. Create or replace leakage-free feature view
            logger.info("Executing %s to refresh vw_fraud_features", feature_views_sql_path.name)
            cur.execute(feature_view_sql)

            cur.execute("SELECT COUNT(*) FROM vw_fraud_features;")
            view_rows = int(cur.fetchone()[0])
            if view_rows != total_rows:
                raise AssertionError(
                    f"Fail-fast: vw_fraud_features row count ({view_rows}) != "
                    f"raw_applications ({total_rows})."
                )
            logger.info("Verified vw_fraud_features successfully (%d rows)", view_rows)

        conn.commit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SQL data quality audits and create vw_fraud_features in PostgreSQL."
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
    run_quality_and_views(settings=settings)


if __name__ == "__main__":
    main()
