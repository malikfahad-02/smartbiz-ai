"""
migrate_db.py — Safe column-addition migration for SmartBiz AI.

Adds new columns introduced in Phase 1 (Inventory Lifecycles) to existing
PostgreSQL tables WITHOUT dropping or recreating them, so all existing data
is preserved.

Each ALTER TABLE is executed inside its own transaction.  If a column already
exists PostgreSQL raises DuplicateColumn (error code 42701); this script
catches that and skips the column cleanly, so it is safe to run multiple times.

Usage:
    cd D:/FYP/receipt_ocr
    python migrate_db.py
"""

from __future__ import annotations

import logging
import sys

import psycopg2.errors
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

# Import the pre-configured engine (reads DATABASE_URL from env / default).
from database_agent import engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Migration manifest — (table, column, column_definition) tuples executed
# in declaration order.
# ---------------------------------------------------------------------------
MIGRATIONS: list[tuple[str, str, str]] = [
    # ── inventory_items ──────────────────────────────────────────────────────
    ("inventory_items", "batch_number",  "VARCHAR"),
    ("inventory_items", "expiry_date",   "DATE"),
    ("inventory_items", "reorder_level", "INTEGER DEFAULT 10"),
    ("inventory_items", "created_at",    "TIMESTAMP DEFAULT NOW()"),

    # ── sale_records ─────────────────────────────────────────────────────────
    ("sale_records",    "tax_rate",          "FLOAT DEFAULT 0"),
    ("sale_records",    "discount_applied",  "FLOAT DEFAULT 0"),
    ("sale_records",    "customer_id",       "INTEGER"),
    ("sale_records",    "item_name",         "VARCHAR"),
    ("sale_records",    "unit_price",        "FLOAT DEFAULT 0"),
    ("sale_records",    "subtotal",          "FLOAT DEFAULT 0"),
    ("sale_records",    "tax_amount",        "FLOAT DEFAULT 0"),
    ("sale_records",    "grand_total",       "FLOAT DEFAULT 0"),
    ("sale_records",    "pdf_filename",      "VARCHAR"),

    # ── finance_entries ──────────────────────────────────────────────────────
    ("finance_entries", "expense_category",  "VARCHAR"),
    ("finance_entries", "created_at",        "TIMESTAMP DEFAULT NOW()"),

    # ── hr_employees ─────────────────────────────────────────────────────────
    ("hr_employees",    "base_salary",       "FLOAT"),
    ("hr_employees",    "is_active",         "BOOLEAN DEFAULT TRUE"),
]


def _add_column(table: str, column: str, definition: str) -> None:
    """Execute a single ALTER TABLE … ADD COLUMN inside its own transaction.

    Silently skips if the column already exists.
    """
    sql = f'ALTER TABLE "{table}" ADD COLUMN "{column}" {definition};'

    # Each ALTER runs in its own connection so a DuplicateColumn error on one
    # column doesn't abort the remaining migrations.
    with engine.connect() as conn:
        # SQLAlchemy 2.x: explicit transaction context required for DDL.
        with conn.begin():
            try:
                conn.execute(text(sql))
                logger.info("  ✓  %-20s  %-22s  %s", table, column, definition)
            except ProgrammingError as exc:
                # Unwrap to the underlying psycopg2 error to inspect the code.
                pg_err = exc.orig
                if isinstance(pg_err, psycopg2.errors.DuplicateColumn):
                    logger.info("  –  %-20s  %-22s  already exists, skipped.", table, column)
                    # Roll back only this sub-transaction so the connection
                    # stays usable for subsequent columns.
                    conn.rollback()
                else:
                    # Unexpected error — re-raise so the operator sees it.
                    raise


def main() -> None:
    logger.info("=" * 60)
    logger.info("SmartBiz AI — Database Migration")
    logger.info("Target: %s", engine.url)
    logger.info("=" * 60)

    failed: list[tuple[str, str, Exception]] = []

    for table, column, definition in MIGRATIONS:
        try:
            _add_column(table, column, definition)
        except Exception as exc:  # noqa: BLE001
            logger.error("  ✗  %s.%s — FAILED: %s", table, column, exc)
            failed.append((table, column, exc))

    logger.info("=" * 60)
    if failed:
        logger.error(
            "Migration completed with %d error(s). "
            "Review the failures above before starting the application.",
            len(failed),
        )
        sys.exit(1)
    else:
        logger.info("All migrations applied successfully.")


if __name__ == "__main__":
    main()
