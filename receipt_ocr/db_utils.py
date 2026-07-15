"""
db_utils.py — Schema-aware, safe read helpers for the SmartBiz chat layer.

Provides:
    get_table_columns()  — runtime column discovery via SQLAlchemy inspect()
    execute_read_db()    — unified SELECT builder with JOINs, date filters,
                           ILIKE search, and Markdown-table output.

All SQL uses sqlalchemy.text() with bound :param parameters for user values.
Table/column names are validated against ALLOWED_TABLES or the live schema
before interpolation — they are NEVER taken from user input verbatim.
"""

from __future__ import annotations

import calendar
import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

import pandas as pd
from tabulate import tabulate as _tabulate
from sqlalchemy import func, inspect, text
from sqlalchemy.engine import Engine
from sqlmodel import Session, col, select

from database_agent import (
    AttendanceLog,
    Customer,
    FinanceEntry,
    HREmployee,
    InventoryItem,
    LeaveRequest,
    get_session,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ALLOWED_TABLES: set[str] = {
    "sale_records",
    "inventory_items",
    "raw_materials",
    "finance_entries",
    "hr_employees",
    "attendance_logs",
    "leave_requests",
    "customers",
    "users",
    "production_batches",
    "bom_items",
    "vendors",
    "purchase_orders",
    "audit_log",
}

# Columns that must never appear in read query output (security)
_EXCLUDED_COLS: dict[str, set] = {
    "users": {"hashed_password"},
}

# Alias → canonical table name normalization for read queries
_TABLE_ALIASES_READ: dict[str, str] = {
    "inventory":    "inventory_items",
    "items":        "inventory_items",
    "products":     "inventory_items",
    "stock":        "inventory_items",
    "sales":        "sale_records",
    "transactions": "sale_records",
    "orders":       "sale_records",
    "employees":    "hr_employees",
    "staff":        "hr_employees",
    "hr":           "hr_employees",
    "finance":      "finance_entries",
    "ledger":       "finance_entries",
    "expenses":     "finance_entries",
    "attendance":   "attendance_logs",
    "leaves":       "leave_requests",
    "leave":        "leave_requests",
    "clients":      "customers",
    "profile":      "users",
    "user":         "users",
    "account":      "users",
    "accounts":     "users",
    "vendor":       "vendors",
    "supplier":     "vendors",
    "suppliers":    "vendors",
    "po":           "purchase_orders",
    "pos":          "purchase_orders",
    "purchase_order": "purchase_orders",
    "purchase_orders": "purchase_orders",
    "raw_material": "raw_materials",
    "raw_materials": "raw_materials",
}

# FK join definitions — only tables that need JOINs are listed with content.
JOIN_MAP: dict[str, dict[str, Any]] = {
    # sale_records stores item_name and customer_name directly (denormalised),
    # so no JOIN is needed. Adding a JOIN caused a duplicate `item_name` column
    # that shadowed the real value with NULL, producing blank table cells.
    "sale_records": {},
    "inventory_items": {},
    "finance_entries": {},
    "hr_employees": {},
    "attendance_logs": {
        "join_clause": "LEFT JOIN hr_employees ON attendance_logs.employee_id = hr_employees.employee_id",
        "extra_columns": ["hr_employees.full_name"],
    },
    "leave_requests": {},
    "customers": {},
    "users": {},
}

# Which date column each table uses (fully qualified for joined queries).
DATE_COLUMN_MAP: dict[str, str] = {
    "sale_records":    "sale_records.sale_date",
    "raw_materials":   "raw_materials.created_at",
    "vendors":         "vendors.created_at",
    "purchase_orders": "purchase_orders.created_at",
    "finance_entries": "finance_entries.entry_date",
    "hr_employees":    "hr_employees.joining_date",
    "attendance_logs": "attendance_logs.date",
    "leave_requests":  "leave_requests.created_at",
    "customers":       "customers.created_at",
    "users":           "users.created_at",
}

# Primary text column used for generic ILIKE searches.
SEARCH_COLUMN_MAP: dict[str, str] = {
    "hr_employees":    "hr_employees.full_name",
    "inventory_items": "inventory_items.item_name",
    "raw_materials":   "raw_materials.item_name",
    "vendors":         "vendors.name",
    "purchase_orders": "purchase_orders.item_name",
    "sale_records":    "sale_records.item_name",   # direct column — no JOIN
    "finance_entries": "finance_entries.description",
    "attendance_logs": "hr_employees.full_name",
    "leave_requests":  "leave_requests.reason",
    "customers":       "customers.full_name",
    "users":           "users.name",
}


# ─────────────────────────────────────────────────────────────────────────────
# Chat grounding (live data injected into the LLM routing prompt)
# ─────────────────────────────────────────────────────────────────────────────

# Static column lists per table — the single source of truth for the "schema"
# half of the chat grounding. Cheap and constant, so they never hit the DB.
_GROUNDING_COLUMNS: dict[str, list[str]] = {
    "inventory_items": ["item_name", "sku", "quantity", "unit_cost", "reorder_level", "batch_number", "expiry_date"],
    "sale_records": ["item_name", "customer_name", "quantity_sold", "sale_price", "sale_date"],
    "finance_entries": ["entry_type", "amount", "category", "expense_category", "description", "entry_date", "created_at"],
    "hr_employees": ["full_name", "department", "salary", "base_salary", "is_active", "joining_date"],
    "attendance_logs": ["employee_id", "date", "status", "created_at"],
    "leave_requests": ["employee_id", "start_date", "end_date", "reason", "is_paid_leave", "status", "created_at"],
    "customers": ["full_name", "email", "phone", "address", "company_name", "created_at"],
    "production_batches": ["batch_id", "product_sku", "product_name", "quantity_to_produce",
                           "assigned_to_name", "deadline", "status", "notes", "created_at"],
    "bom_items": ["finished_product_sku", "raw_material_sku", "quantity_per_unit"],
    "vendors": ["name", "contact_person", "contact_email", "contact_phone", "lead_time_days", "address",
                "category", "is_active", "is_default", "email_enabled", "created_at"],
    "purchase_orders": ["item_name", "vendor_name", "sku", "target_table", "quantity", "unit_cost",
                        "total_cost", "unit_of_measure", "status", "is_auto_generated", "expected_date",
                        "received_quantity", "email_sent", "email_sent_at", "email_error", "created_at"],
}

# Per-sample cap — keeps the prompt bounded in tokens. Do not raise without reason.
_GROUNDING_SAMPLE_LIMIT = 40

# The three name-grounding tables and the result key each sample populates.
_GROUNDING_SAMPLE_KEY: dict[str, str] = {
    "inventory_items": "sample_item_names",
    "hr_employees": "sample_employee_names",
    "customers": "sample_customer_names",
}


def _grounding_sample_stmt(table_name: str):
    """Return the SELECT statement that samples distinct identifying names for one
    grounding table, or None if the table isn't name-grounded.

    Uses GROUP BY + MAX(created_at) rather than DISTINCT + ORDER BY created_at,
    because Postgres rejects a SELECT DISTINCT whose ORDER BY column isn't selected.
    """
    if table_name == "inventory_items":
        return (
            select(InventoryItem.item_name)
            .group_by(col(InventoryItem.item_name))  # type: ignore[arg-type]
            .order_by(func.max(InventoryItem.created_at).desc())
            .limit(_GROUNDING_SAMPLE_LIMIT)
        )
    if table_name == "hr_employees":
        return (
            select(HREmployee.full_name)
            .where(HREmployee.is_active == True)  # noqa: E712
            .distinct()
            .order_by(col(HREmployee.full_name))  # type: ignore[arg-type]
            .limit(_GROUNDING_SAMPLE_LIMIT)
        )
    if table_name == "customers":
        return (
            select(Customer.full_name)
            .group_by(col(Customer.full_name))  # type: ignore[arg-type]
            .order_by(func.max(Customer.created_at).desc())
            .limit(_GROUNDING_SAMPLE_LIMIT)
        )
    return None


def get_table_grounding_sample(table_name: str) -> list:
    """Live sample of distinct identifying names for ONE grounding table.

    Opens its OWN short-lived session with a 500ms statement timeout (isolated, so a
    timeout can't leak elsewhere) and returns [] on any failure — never raises. This
    is the cheap, single-table primitive reused by both get_chat_grounding_context()
    (full build) and live_cache.refresh_cache_table() (per-write refresh).
    """
    stmt = _grounding_sample_stmt(table_name)
    if stmt is None:
        return []
    try:
        with get_session() as session:
            try:
                session.exec(text("SET LOCAL statement_timeout = '500ms'"))  # type: ignore[call-overload]
            except Exception as exc:  # noqa: BLE001
                logger.warning("could not set statement_timeout for grounding sample: %s", exc)
            rows = session.exec(stmt).all()
            return [r for r in rows if r]
    except Exception as exc:  # noqa: BLE001
        logger.warning("grounding sample for %s failed (returning []): %s", table_name, exc)
        return []


def get_chat_grounding_context(db_session: Optional[Session] = None) -> dict:
    """Live grounding data for the chat LLM prompt: column lists plus a bounded
    sample of real distinct values for the columns most likely to be referenced
    by name, so the LLM can judge whether an entity the user mentions exists.

    Returns a dict keyed by table name; identifying tables also carry a sample
    list (``sample_item_names`` / ``sample_employee_names`` / ``sample_customer_names``).

    NEVER raises and NEVER blocks the chat pipeline: it opens its OWN short-lived
    session (so a per-statement timeout can't leak into the request session, and it
    works even when ``db_session`` is None), caps each query with a 500ms statement
    timeout, and wraps every query in try/except returning an empty sample on any
    failure (e.g. a table that doesn't exist yet). ``db_session`` is accepted for
    signature compatibility but intentionally not used.

    Future optimization (not implemented): cache the result with a short TTL
    (~30s) since it runs on every chat message. The queries are simple indexed
    ``SELECT DISTINCT ... LIMIT 40`` lookups, so the uncached version is fine for now.
    """
    # Columns-only baseline; samples are filled in best-effort below. Each sample
    # query is isolated in get_table_grounding_sample() (own session, never raises),
    # so one failing table can't affect the others or the columns baseline.
    grounding: dict = {table: {"columns": list(cols)} for table, cols in _GROUNDING_COLUMNS.items()}
    for table, sample_key in _GROUNDING_SAMPLE_KEY.items():
        grounding[table][sample_key] = get_table_grounding_sample(table)
    return grounding


# ─────────────────────────────────────────────────────────────────────────────
# Schema introspection
# ─────────────────────────────────────────────────────────────────────────────

def get_table_columns(engine: Engine, table_name: str) -> list[str]:
    """Return the actual column names for *table_name* from the live DB."""
    inspector = inspect(engine)
    return [col["name"] for col in inspector.get_columns(table_name)]


# ─────────────────────────────────────────────────────────────────────────────
# Proactive low-stock alerts
# ─────────────────────────────────────────────────────────────────────────────

def get_low_stock_alerts(db_session: Session, target_table: str = "inventory_items") -> list[dict]:
    """Return structured alert dicts for items whose total quantity across all batches
    is at or below their reorder_level.

    target_table selects the stock table: "inventory_items" (default) or
    "raw_materials". Default keeps every existing caller unchanged.

    Returns unified schema: [{"type", "message", "severity"}]
    """
    from database_agent import InventoryItem, RawMaterial  # type: ignore[import]
    Model = RawMaterial if target_table == "raw_materials" else InventoryItem

    try:
        results = db_session.exec(
            select(
                Model.item_name,
                func.sum(Model.quantity).label("total_qty"),
                func.min(Model.reorder_level).label("reorder_level"),
            )
            .group_by(Model.item_name)
            .having(
                func.sum(Model.quantity) <= func.min(Model.reorder_level)
            )
        ).all()

        alerts: list[dict] = []
        for item_name, total_qty_val, reorder_level_val in results:  # type: ignore[misc]
            total_qty = int(total_qty_val)  # type: ignore[arg-type]
            alerts.append({
                "type":     "low_stock",
                "message":  (
                    f"{item_name}: only {total_qty} units remaining "
                    f"(Reorder threshold: {int(reorder_level_val)})"
                ),
                "severity": "critical" if total_qty == 0 else "warning",
            })
        return alerts
    except Exception as exc:
        logger.warning("get_low_stock_alerts failed: %s", exc)
        return []


def get_expiry_alerts(db_session: Session, target_table: str = "inventory_items") -> list[dict]:
    """Return structured alert dicts for stock batches expiring within 7 days or already
    expired.  Skips NULL expiry_date (non-perishables) and zero-qty rows.

    target_table selects the stock table: "inventory_items" (default) or
    "raw_materials". Default keeps every existing caller unchanged.

    Returns unified schema: [{"type", "message", "severity"}]
    Sorted nearest expiry first (most urgent at the top).
    """
    from database_agent import InventoryItem, RawMaterial  # type: ignore[import]
    Model = RawMaterial if target_table == "raw_materials" else InventoryItem

    try:
        today              = date.today()
        critical_threshold = today + timedelta(days=3)
        warning_threshold  = today + timedelta(days=7)

        batches = db_session.exec(
            select(Model)
            .where(Model.expiry_date.is_not(None))   # type: ignore[union-attr]  # skip non-perishables
            .where(Model.expiry_date <= warning_threshold)  # type: ignore[operator]
            .where(Model.quantity > 0)               # skip depleted batches
            .order_by(Model.expiry_date)             # type: ignore[arg-type]  # nearest expiry first
        ).all()

        alerts: list[dict] = []
        for batch in batches:
            if batch.expiry_date is None:
                continue
            days_left   = (batch.expiry_date - today).days
            batch_label = f" (Batch: {batch.batch_number})" if batch.batch_number else ""

            if days_left < 0:
                msg      = (
                    f"{batch.item_name}{batch_label} EXPIRED {abs(days_left)} day(s) ago. "
                    f"{batch.quantity} units still in stock."
                )
                severity = "critical"
            elif days_left <= 3:
                msg      = (
                    f"{batch.item_name}{batch_label} expires in {days_left} day(s). "
                    f"{batch.quantity} units remaining."
                )
                severity = "critical"
            else:
                msg      = (
                    f"{batch.item_name}{batch_label} expires in {days_left} day(s). "
                    f"{batch.quantity} units remaining."
                )
                severity = "warning"

            alerts.append({"type": "expiry", "message": msg, "severity": severity})

        return alerts
    except Exception as exc:
        logger.warning("get_expiry_alerts failed: %s", exc)
        return []


def get_raw_material_alerts(db_session: Session) -> list[dict]:
    """Low-stock + expiry alerts for raw_materials — mirrors the inventory alerts but
    queries the RawMaterial table. Unified schema: [{"type", "message", "severity"}],
    nearest-expiry/low-stock first. Never raises (returns [] on failure)."""
    from database_agent import RawMaterial  # type: ignore[import]

    alerts: list[dict] = []
    # Low stock — total quantity per material at/under its reorder level.
    try:
        results = db_session.exec(
            select(
                RawMaterial.item_name,
                func.sum(RawMaterial.quantity).label("total_qty"),
                func.min(RawMaterial.reorder_level).label("reorder_level"),
            )
            .group_by(RawMaterial.item_name)
            .having(func.sum(RawMaterial.quantity) <= func.min(RawMaterial.reorder_level))
        ).all()
        for item_name, total_qty_val, reorder_level_val in results:  # type: ignore[misc]
            total_qty = int(total_qty_val)  # type: ignore[arg-type]
            alerts.append({
                "type": "low_stock",
                "message": (
                    f"{item_name}: only {total_qty} units remaining "
                    f"(Reorder threshold: {int(reorder_level_val)})"
                ),
                "severity": "critical" if total_qty == 0 else "warning",
            })
    except Exception as exc:
        logger.warning("get_raw_material_alerts (low stock) failed: %s", exc)

    # Expiry — materials expiring within 7 days or already expired.
    try:
        today = date.today()
        warning_threshold = today + timedelta(days=7)
        batches = db_session.exec(
            select(RawMaterial)
            .where(RawMaterial.expiry_date.is_not(None))      # type: ignore[union-attr]
            .where(RawMaterial.expiry_date <= warning_threshold)  # type: ignore[operator]
            .where(RawMaterial.quantity > 0)
            .order_by(RawMaterial.expiry_date)                # type: ignore[arg-type]
        ).all()
        for batch in batches:
            if batch.expiry_date is None:
                continue
            days_left = (batch.expiry_date - today).days
            batch_label = f" (Batch: {batch.batch_number})" if batch.batch_number else ""
            if days_left < 0:
                msg = (f"{batch.item_name}{batch_label} EXPIRED {abs(days_left)} day(s) ago. "
                       f"{batch.quantity} units still in stock.")
                severity = "critical"
            else:
                msg = (f"{batch.item_name}{batch_label} expires in {days_left} day(s). "
                       f"{batch.quantity} units remaining.")
                severity = "critical" if days_left <= 3 else "warning"
            alerts.append({"type": "expiry", "message": msg, "severity": severity})
    except Exception as exc:
        logger.warning("get_raw_material_alerts (expiry) failed: %s", exc)

    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# WHERE-clause builder
# ─────────────────────────────────────────────────────────────────────────────

def build_where_clause(table: str, search_term: str) -> tuple[str, dict]:
    """Return ``(sql_fragment, params)`` for the given *search_term*.

    Special values:
        ``"all"`` / ``""``      → no filter (``1=1``)
        ``"current_month"``     → date column >= start of current month
        ``"today"``             → date column = today
        anything else           → ILIKE on the table's primary text column
    """
    term = (search_term or "").strip().lower()
    date_col = DATE_COLUMN_MAP.get(table)

    if term in ("all", ""):
        return "1=1", {}

    if term == "current_month" and date_col:
        return f"{date_col} >= date_trunc('month', CURRENT_DATE)", {}

    if term == "last_month" and date_col:
        return (
            f"{date_col} >= date_trunc('month', CURRENT_DATE - INTERVAL '1 month') "
            f"AND {date_col} < date_trunc('month', CURRENT_DATE)"
        ), {}

    if term == "today" and date_col:
        return f"{date_col}::date = CURRENT_DATE", {}

    if term == "yesterday" and date_col:
        return f"{date_col}::date = CURRENT_DATE - 1", {}

    if term == "this_week" and date_col:
        return f"{date_col}::date >= date_trunc('week', CURRENT_DATE)", {}

    if term == "last_week" and date_col:
        return (
            f"{date_col} >= date_trunc('week', CURRENT_DATE - INTERVAL '7 days') "
            f"AND {date_col} < date_trunc('week', CURRENT_DATE)"
        ), {}

    if term == "this_month" and date_col:
        return f"{date_col} >= date_trunc('month', CURRENT_DATE)", {}

    if term == "last_6_months" and date_col:
        return f"{date_col} >= CURRENT_DATE - INTERVAL '183 days'", {}

    if term == "this_year" and date_col:
        return f"{date_col} >= date_trunc('year', CURRENT_DATE)", {}

    # year_YYYY pattern  e.g. "year_2024"
    _m = re.match(r'^year_(\d{4})$', term)
    if _m and date_col:
        yr = int(_m.group(1))
        return (
            f"{date_col} >= :yr_start AND {date_col} < :yr_end"
        ), {"yr_start": f"{yr}-01-01", "yr_end": f"{yr + 1}-01-01"}

    # month_M_YYYY pattern  e.g. "month_3_2024" or "month_03_2024"
    _m = re.match(r'^month_(\d{1,2})_(\d{4})$', term)
    if _m and date_col:
        mo, yr = int(_m.group(1)), int(_m.group(2))
        _, last_day = calendar.monthrange(yr, mo)
        return (
            f"{date_col} >= :mo_start AND {date_col} <= :mo_end"
        ), {"mo_start": f"{yr}-{mo:02d}-01", "mo_end": f"{yr}-{mo:02d}-{last_day:02d}"}

    # q{N}_{YYYY} pattern  e.g. "q1_2024"
    _m = re.match(r'^q([1-4])_(\d{4})$', term)
    if _m and date_col:
        qtr, yr = int(_m.group(1)), int(_m.group(2))
        start_month = (qtr - 1) * 3 + 1
        end_month = start_month + 2
        _, last_day = calendar.monthrange(yr, end_month)
        return (
            f"{date_col} >= :q_start AND {date_col} <= :q_end"
        ), {"q_start": f"{yr}-{start_month:02d}-01", "q_end": f"{yr}-{end_month:02d}-{last_day:02d}"}

    # Finance entry_type shortcuts — exact match prevents EXPENSE/REVENUE cross-contamination
    if table == "finance_entries":
        if term in ("expense", "expenses", "spending", "cost", "costs", "expenditure"):
            return "UPPER(finance_entries.entry_type) = 'EXPENSE'", {}
        if term in ("revenue", "revenues", "income", "incomes", "earnings"):
            return "UPPER(finance_entries.entry_type) = 'REVENUE'", {}

    # Generic text search on the primary searchable column.
    # Special case: attendance status terms search the status column directly.
    if table == "attendance_logs" and search_term.strip().capitalize() in ("Present", "Absent", "Leave"):
        return "LOWER(attendance_logs.status) = LOWER(:term)", {"term": search_term.strip()}
    search_col = SEARCH_COLUMN_MAP.get(table)
    if search_col:
        return f"LOWER(CAST({search_col} AS TEXT)) LIKE LOWER(:term)", {
            "term": f"%{search_term}%",
        }

    # Fallback: no searchable column defined — return everything.
    return "1=1", {}


# ─────────────────────────────────────────────────────────────────────────────
# Unified read executor
# ─────────────────────────────────────────────────────────────────────────────

def execute_read_db(engine: Engine, target_table: str, search_term: str) -> dict:
    """Build and run a safe SELECT, returning a dict with 'response' (str) and
    'table_data' (dict | None) for structured PDF/table rendering.

    Never raises — all exceptions are caught and returned in the dict.
    """
    if target_table not in ALLOWED_TABLES:
        # Normalize / alias resolution for read path
        _norm = target_table.strip().lower().replace(" ", "_").replace("-", "_")
        target_table = _norm if _norm in ALLOWED_TABLES else _TABLE_ALIASES_READ.get(_norm, target_table)

    if target_table not in ALLOWED_TABLES:
        return {
            "response": f"Unknown table: `{target_table}`. Allowed: {', '.join(sorted(ALLOWED_TABLES))}",
            "table_data": None,
        }

    try:
        actual_cols = get_table_columns(engine, target_table)
        if not actual_cols:
            return {"response": f"No columns found for table `{target_table}`.", "table_data": None}

        # Exclude sensitive columns (e.g. hashed_password on users table)
        _excluded = _EXCLUDED_COLS.get(target_table, set())
        select_parts = [f"{target_table}.{col}" for col in actual_cols if col not in _excluded]
        join_info = JOIN_MAP.get(target_table, {})
        extra_cols = join_info.get("extra_columns", [])
        select_parts.extend(extra_cols)
        join_clause = join_info.get("join_clause", "")

        where_sql, params = build_where_clause(target_table, search_term)
        sql = text(
            f"SELECT {', '.join(select_parts)} FROM {target_table} {join_clause} "
            f"WHERE {where_sql} ORDER BY 1 DESC LIMIT 100"
        )

        with engine.connect() as conn:
            result = conn.execute(sql, params)
            col_names = list(result.keys())
            rows = result.fetchall()

        if not rows:
            label = search_term or "all"
            display_cols_empty = [c.replace("_", " ").title() for c in col_names]
            report_title_empty = f"{target_table.replace('_', ' ').title()} — Query Results"
            return {
                "response": f"No records found in `{target_table}` for '{label}'.",
                "table_data": {
                    "title": report_title_empty,
                    "columns": display_cols_empty,
                    "rows": [],
                    "summary_lines": ["No records found."],
                },
                "file_url": None,
            }

        rows_list = [list(row) for row in rows]
        md = _tabulate(rows_list, headers=col_names, tablefmt="github")
        display_cols = [c.replace("_", " ").title() for c in col_names]
        str_rows = [[str(cell) if cell is not None else "—" for cell in row] for row in rows_list]

        # Build a human-friendly title for the report
        term_lower = (search_term or "").strip().lower()
        if target_table == "sale_records":
            if term_lower == "current_month":
                month_label = date.today().strftime("%B %Y")
                report_title = f"Sales Report — {month_label}"
            elif term_lower == "today":
                today_label = date.today().strftime("%B %d, %Y")
                report_title = f"Sales Report — {today_label}"
            elif term_lower and term_lower != "all":
                report_title = f"Sales Report — {search_term}"
            else:
                report_title = "Sales Report — All Records"
        else:
            report_title = f"{target_table.replace('_', ' ').title()} — Query Results"

        table_data = {
            "title": report_title,
            "columns": display_cols,
            "rows": str_rows,
            "summary_lines": [f"Total Records: {len(rows)}"],
        }
        try:
            from report_pdf_service import generate_report_pdf
            pdf_filename = generate_report_pdf(
                title=table_data["title"],
                columns=display_cols,
                rows=str_rows,
                summary_lines=table_data["summary_lines"],
            )
            file_url = f"/api/reports/{pdf_filename}" if pdf_filename else None
        except Exception:
            file_url = None
        return {"response": f"**{len(rows)} record(s)** found.", "table_data": table_data, "file_url": file_url}

    except Exception as exc:
        logger.exception("execute_read_db failed for %s", target_table)
        return {"response": f"Database query failed: {exc}", "table_data": None, "file_url": None}
