"""
executive_service.py — Track D — Executive Reporting & Productivity.

Computes cross-module KPIs (HR attendance, Production, Sales, Finance, SCM) from
the existing tables — no new tables. Every KPI is independent and fully guarded:
one failing query never crashes the bundle, and KPIs that touch optional tables
(purchase_orders, vendors, bom_items) degrade to a safe "unavailable" result.

Pattern mirrors scm_service.py: module-level logger, raw SQL via engine.connect()
for fast cross-table analytics, float()/int() casts so Decimals JSON-serialize,
COALESCE(..., 0) so empty periods return 0 rather than None.
"""

import logging
import math  # noqa: F401  (kept for parity with service modules / future ratios)
from datetime import datetime, date, timedelta
from typing import Optional  # noqa: F401

from sqlalchemy import text
from sqlmodel import Session  # noqa: F401  (type reference for db_session params)

from database_agent import engine, save_chat_message, get_recent_chat_history
from tz_utils import local_now

logger = logging.getLogger(__name__)

EXECUTIVE_CACHE_SESSION = "executive_summary_cache"
EXECUTIVE_CACHE_TTL_HOURS = 6


# ═══════════════════════════════════════════════════════════════════════════════
# Date range helper
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_date_range(range_key: str) -> tuple[date, date]:
    """Convert a range_key string to (start_date, end_date).

    Supported: "today", "week" (DEFAULT, last 7 days incl. today), "month"
    (calendar-month start → today), "last_month" (full previous calendar month).
    Unrecognized values fall back to "week".
    """
    today = local_now().date()
    if range_key == "today":
        return today, today
    elif range_key == "month":
        return today.replace(day=1), today
    elif range_key == "last_month":
        first_of_this = today.replace(day=1)
        last_of_prev = first_of_this - timedelta(days=1)
        return last_of_prev.replace(day=1), last_of_prev
    else:  # "week" is the default
        return today - timedelta(days=6), today


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 1 — Units produced
# ═══════════════════════════════════════════════════════════════════════════════

def get_units_produced(start: date, end: date) -> int:
    """Total units from FINISHED production batches in the period. 0 on any failure."""
    try:
        with engine.connect() as conn:
            val = conn.execute(
                text(
                    "SELECT COALESCE(SUM(quantity_to_produce), 0) FROM production_batches "
                    "WHERE status = 'FINISHED' AND finished_at::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar()
            return int(val or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_units_produced failed (production_batches may be missing): %s", exc)
        return 0


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 2 — Labor efficiency (units per person-day)
# ═══════════════════════════════════════════════════════════════════════════════

def get_labor_efficiency(start: date, end: date) -> dict:
    """Units produced / attendance person-days present."""
    units = get_units_produced(start, end)
    present = 0
    try:
        with engine.connect() as conn:
            present = int(conn.execute(
                text(
                    "SELECT COALESCE(COUNT(*), 0) FROM attendance_logs "
                    "WHERE status = 'Present' AND date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_labor_efficiency present-days failed: %s", exc)

    efficiency = round(units / present, 2) if present > 0 else 0.0
    return {
        "units_produced": units,
        "present_days": present,
        "units_per_person_day": efficiency,
        "label": f"{efficiency} units/person-day",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 3 — COGS and gross margin
# ═══════════════════════════════════════════════════════════════════════════════

def get_cogs_and_margin(start: date, end: date) -> dict:
    """COGS = raw-material cost consumed by FINISHED batches in the period.

    bom_items.raw_material_sku references inventory_items.sku, which is NON-unique.
    To avoid a JOIN fan-out (multiple inventory rows per sku → inflated SUM), we
    pre-average unit_cost per sku in a subquery so each sku contributes one cost.
    """
    cogs = 0.0
    try:
        with engine.connect() as conn:
            cogs = float(conn.execute(
                text(
                    "SELECT COALESCE(SUM(b.quantity_to_produce * bi.quantity_per_unit * rm.avg_cost), 0) "
                    "FROM production_batches b "
                    "JOIN bom_items bi ON bi.finished_product_sku = b.product_sku "
                    "JOIN (SELECT sku, AVG(unit_cost) AS avg_cost FROM inventory_items "
                    "      WHERE sku IS NOT NULL GROUP BY sku) rm "
                    "  ON rm.sku = bi.raw_material_sku "
                    "WHERE b.status = 'FINISHED' "
                    "  AND b.finished_at::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_cogs_and_margin COGS failed (bom_items/production may be missing): %s", exc)
        cogs = 0.0

    revenue = 0.0
    try:
        with engine.connect() as conn:
            revenue = float(conn.execute(
                text(
                    "SELECT COALESCE(SUM(amount), 0) FROM finance_entries "
                    "WHERE entry_type = 'REVENUE' AND entry_date::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_cogs_and_margin revenue failed: %s", exc)

    # margin = (revenue - cogs) / revenue * 100. With no COGS data this yields 100%
    # automatically when there is revenue; 0 when there is no revenue at all.
    gross_margin = ((revenue - cogs) / revenue * 100) if revenue > 0 else 0.0
    return {
        "cogs": round(cogs, 2),
        "revenue": round(revenue, 2),
        "gross_margin_pct": round(gross_margin, 1),
        "gross_profit": round(revenue - cogs, 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 4 — Top revenue SKU (period-scoped)
# ═══════════════════════════════════════════════════════════════════════════════

def get_top_revenue_sku(start: date, end: date) -> dict:
    """Single best-selling product by revenue for the period.

    grand_total is nullable; fall back to sale_price * quantity_sold (the same
    pattern finance_service.get_top_products uses).
    """
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT item_name, "
                    "       COALESCE(SUM(grand_total), SUM(sale_price * quantity_sold)) AS total_revenue, "
                    "       COALESCE(SUM(quantity_sold), 0) AS total_units "
                    "FROM sale_records "
                    "WHERE sale_date::date BETWEEN :start AND :end AND item_name IS NOT NULL "
                    "GROUP BY item_name ORDER BY total_revenue DESC LIMIT 1"
                ),
                {"start": start, "end": end},
            ).fetchone()
            if not row:
                return {"item_name": None, "total_revenue": 0, "total_units": 0}
            return {
                "item_name": row[0],
                "total_revenue": round(float(row[1] or 0), 2),
                "total_units": int(row[2] or 0),
            }
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_top_revenue_sku failed: %s", exc)
        return {"item_name": None, "total_revenue": 0, "total_units": 0}


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 5 — PO fulfillment rate  (requires purchase_orders, Track C)
# ═══════════════════════════════════════════════════════════════════════════════

def get_po_fulfillment_rate(start: date, end: date) -> dict:
    """RECEIVED / total POs created in the period. Degrades if the table is absent."""
    try:
        with engine.connect() as conn:
            total_pos = int(conn.execute(
                text("SELECT COUNT(*) FROM purchase_orders WHERE created_at::date BETWEEN :start AND :end"),
                {"start": start, "end": end},
            ).scalar() or 0)
            received_pos = int(conn.execute(
                text(
                    "SELECT COUNT(*) FROM purchase_orders "
                    "WHERE status = 'RECEIVED' AND created_at::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
        rate = (received_pos / total_pos * 100) if total_pos > 0 else None
        return {
            "total_pos": total_pos,
            "received_pos": received_pos,
            "fulfillment_rate_pct": round(rate, 1) if rate is not None else None,
            "available": True,
        }
    except Exception:  # noqa: BLE001
        logger.warning("executive_service: purchase_orders table unavailable")
        return {"total_pos": 0, "received_pos": 0, "fulfillment_rate_pct": None, "available": False}


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 6 — Payroll / revenue ratio
# ═══════════════════════════════════════════════════════════════════════════════

def get_payroll_revenue_ratio(start: date, end: date) -> dict:
    """Payroll expense as a percentage of revenue for the period."""
    payroll_expense = 0.0
    revenue = 0.0
    try:
        with engine.connect() as conn:
            payroll_expense = float(conn.execute(
                text(
                    "SELECT COALESCE(SUM(amount), 0) FROM finance_entries "
                    "WHERE entry_type = 'EXPENSE' "
                    "  AND (LOWER(expense_category) LIKE '%payroll%' OR LOWER(description) LIKE '%payroll%') "
                    "  AND entry_date::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
            revenue = float(conn.execute(
                text(
                    "SELECT COALESCE(SUM(amount), 0) FROM finance_entries "
                    "WHERE entry_type = 'REVENUE' AND entry_date::date BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar() or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_payroll_revenue_ratio failed: %s", exc)

    ratio = (payroll_expense / revenue * 100) if revenue > 0 else None
    return {
        "payroll_expense": round(payroll_expense, 2),
        "revenue": round(revenue, 2),
        "ratio_pct": round(ratio, 1) if ratio is not None else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# KPI 7 — Stockout risk count  (requires scm_service stockout forecast)
# ═══════════════════════════════════════════════════════════════════════════════

def get_stockout_risk_count() -> dict:
    """Count of items at Critical / Warning stockout risk. Degrades if SCM is absent."""
    try:
        from scm_service import get_stockout_forecast
        forecast = get_stockout_forecast()
        critical = sum(1 for f in forecast if f.get("risk") == "Critical")
        warning = sum(1 for f in forecast if f.get("risk") == "Warning")
        return {"critical": critical, "warning": warning, "available": True}
    except Exception:  # noqa: BLE001
        logger.warning("executive_service: scm_service unavailable for stockout")
        return {"critical": 0, "warning": 0, "available": False}


# ═══════════════════════════════════════════════════════════════════════════════
# Labor efficiency trend (per-day, for the line chart)
# ═══════════════════════════════════════════════════════════════════════════════

def get_labor_efficiency_trend(start: date, end: date) -> list[dict]:
    """Day-by-day units-per-person-day for the chart. [] on failure / no data."""
    try:
        with engine.connect() as conn:
            units_rows = conn.execute(
                text(
                    "SELECT finished_at::date AS day, COALESCE(SUM(quantity_to_produce), 0) AS units "
                    "FROM production_batches "
                    "WHERE status = 'FINISHED' AND finished_at::date BETWEEN :start AND :end "
                    "GROUP BY day ORDER BY day"
                ),
                {"start": start, "end": end},
            ).fetchall()
            attend_rows = conn.execute(
                text(
                    "SELECT date AS day, COUNT(*) AS present FROM attendance_logs "
                    "WHERE status = 'Present' AND date BETWEEN :start AND :end "
                    "GROUP BY date ORDER BY date"
                ),
                {"start": start, "end": end},
            ).fetchall()

        units_by_day = {str(r[0]): int(r[1]) for r in units_rows}
        attend_by_day = {str(r[0]): int(r[1]) for r in attend_rows}
        all_days = sorted(set(units_by_day) | set(attend_by_day))

        result = []
        for d in all_days:
            units = units_by_day.get(d, 0)
            present = attend_by_day.get(d, 0)
            eff = round(units / present, 2) if present > 0 else 0
            result.append({"date": d, "efficiency": eff, "units": units, "present": present})
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_labor_efficiency_trend failed: %s", exc)
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Master bundle
# ═══════════════════════════════════════════════════════════════════════════════

def get_all_kpis(range_key: str = "week") -> dict:
    """Bundle every KPI into one dict. Each sub-KPI is independent — one failure
    does not affect the others. Always returns a complete dict."""
    start, end = _resolve_date_range(range_key)

    labor = get_labor_efficiency(start, end)
    cogs_data = get_cogs_and_margin(start, end)
    top_sku = get_top_revenue_sku(start, end)
    po_data = get_po_fulfillment_rate(start, end)
    payroll = get_payroll_revenue_ratio(start, end)
    stockout = get_stockout_risk_count()
    units = labor.get("units_produced", 0)

    return {
        "period": {"range_key": range_key, "start": str(start), "end": str(end)},
        "units_produced": units,
        "labor_efficiency": labor,
        "cogs_and_margin": cogs_data,
        "top_revenue_sku": top_sku,
        "po_fulfillment": po_data,
        "payroll_ratio": payroll,
        "stockout_risk": stockout,
        "generated_at": local_now().isoformat(),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Summary cache (reuses the chat_messages table + its 48h TTL infrastructure)
# ═══════════════════════════════════════════════════════════════════════════════

def get_cached_summary(db_session) -> Optional[dict]:
    """Return the cached summary if it exists and is < 6 hours old, else None."""
    try:
        history = get_recent_chat_history(
            session_id=EXECUTIVE_CACHE_SESSION,
            db_session=db_session,
        )
        if not history:
            return None
        # history is oldest→newest; the freshest assistant row is the live summary.
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                created_at = msg.get("created_at")
                if not created_at:
                    return None
                if isinstance(created_at, str):
                    created_at = datetime.fromisoformat(created_at)
                # local_now() is tz-aware while the stored timestamp is naive — compare
                # both as naive local time to avoid an aware/naive subtraction error.
                now_naive = local_now().replace(tzinfo=None)
                age_hours = (now_naive - created_at.replace(tzinfo=None)).total_seconds() / 3600
                if age_hours < EXECUTIVE_CACHE_TTL_HOURS:
                    return {
                        "summary": msg["content"],
                        "cached_at": str(created_at),
                        "age_hours": round(age_hours, 1),
                        "from_cache": True,
                    }
                return None  # newest assistant entry is stale → regenerate
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_cached_summary failed: %s", exc)
        return None


def cache_summary(summary: str, kpi_dict: dict, db_session) -> None:
    """Persist the generated summary (+ the KPI snapshot it came from) to the cache."""
    try:
        import json
        save_chat_message(
            session_id=EXECUTIVE_CACHE_SESSION,
            role="user",
            content=json.dumps({"kpi_snapshot": kpi_dict}, default=str),
            db_session=db_session,
        )
        save_chat_message(
            session_id=EXECUTIVE_CACHE_SESSION,
            role="assistant",
            content=summary,
            db_session=db_session,
        )
        db_session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache_summary failed: %s", exc)
