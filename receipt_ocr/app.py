"""
app.py - Pure-Python Orchestration Module for SmartBiz AI.

Migrated from Streamlit prototype to stateless functions.
All streamlit imports and UI code have been removed.
The FastAPI gateway (main.py) imports these functions directly.

Public API:
    get_extractor()            -> RobustReceiptExtractor (singleton)
    run_ocr(image_bytes)       -> dict (OCR result)
    run_agent(ocr, command)    -> list|dict|None (pending action)
    handle_chat(msg, history)  -> dict (intent + response + payload)
    execute_action(payload)    -> dict (ok + message)
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, List, Optional

from robust_inference import RobustReceiptExtractor
from database_agent import (
    generate_database_action,
    engine,
    get_session,
    init_db,
    InventoryItem,
    SaleRecord,
    FinanceEntry,
    HREmployee,
)
from chat_engine import process_chat
from database_execution import (
    execute_orm_action as _db_execute_orm_action,
    execute_single_action,
    execute_advanced_query,
    preview_sale,
    preview_inventory_upsert,
    enrich_inventory_payload,
)
from db_utils import execute_read_db, ALLOWED_TABLES

logger = logging.getLogger(__name__)

# Create all tables if they don't exist
init_db()


# ============================================================================
# Model Singleton (replaces @st.cache_resource)
# ============================================================================
_extractor: Optional[RobustReceiptExtractor] = None


def get_extractor() -> RobustReceiptExtractor:
    """Lazy-load the LayoutLMv3 receipt extractor. Thread-safe singleton."""
    global _extractor
    if _extractor is None:
        logger.info("Loading RobustReceiptExtractor (first call)...")
        _extractor = RobustReceiptExtractor(model_dir="./smartbiz_layoutlmv3_model")
        logger.info("RobustReceiptExtractor loaded successfully.")
    return _extractor


# ============================================================================
# OCR Pipeline
# ============================================================================

def run_ocr(image_bytes: bytes) -> dict:
    """Run LayoutLMv3 + EasyOCR on raw image bytes.

    Returns dict with keys: store_name, date, line_items, grand_total.
    """
    extractor = get_extractor()
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(image_bytes)
        return extractor.extract(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ============================================================================
# Agent Pipeline
# ============================================================================

def run_agent(ocr_result: dict, user_command: str = "") -> list | dict | None:
    """Map OCR result to database action payload via Qwen 2.5 Coder.

    Returns list[dict] | dict on success, None on failure.

    After the LLM produces a payload we normalise it into the unified OCR batch
    format expected by the HITL modal:

        {
            "intent": "modify_db",
            "target_table": "batch_inventory",
            "transaction_type": "add",        # "add" | "deduct"
            "data": [
                {
                    "item_name": str,
                    "quantity": int,
                    "unit_cost": float,
                    "batch_number": null,
                    "expiry_date": null,
                },
                ...
            ]
        }

    The `batch_number` and `expiry_date` keys are always present (null by default)
    so the frontend HITL form knows to render inputs for them.
    """
    if not user_command.strip():
        user_command = "Process this receipt and insert the data into the appropriate table"

    raw = generate_database_action(
        user_input=user_command,
        ocr_json=ocr_result,
    )
    if raw is None:
        # LLM is unavailable or failed — build the payload directly from OCR
        ocr_items = ocr_result.get("line_items", [])
        if ocr_items:
            logger.warning("run_agent: LLM failed, falling back to OCR-direct payload")
            return _normalise_ocr_payload([], ocr_result)
        return None

    return _normalise_ocr_payload(raw, ocr_result)


def _normalise_ocr_payload(raw: list | dict, ocr_result: dict) -> dict:
    """Convert whatever shape the LLM returned into the canonical OCR batch format.

    Handles three source shapes:
      A) list[dict]  — multiple action dicts from the old agent
      B) single dict with "line_items" inside data
      C) single dict with a flat "data" dict (single item)

    Always returns a single dict with the new schema.
    """
    line_items_src: list[dict] = []

    actions = raw if isinstance(raw, list) else [raw]

    for act in actions:
        if not isinstance(act, dict):
            continue
        data = act.get("data", {})
        if not isinstance(data, dict):
            continue

        items = data.get("line_items")
        if isinstance(items, list):
            for li in items:
                line_items_src.append({
                    "item_name":    li.get("product_name") or li.get("item_name", ""),
                    "quantity":     li.get("quantity", 1),
                    "unit_cost":    li.get("unit_price") or li.get("unit_cost", 0.0),
                    "batch_number": li.get("batch_number", None),
                    "expiry_date":  li.get("expiry_date", None),
                })
        else:
            # Flat data dict — single item
            item_name = data.get("item_name", "")
            if item_name:
                line_items_src.append({
                    "item_name":    item_name,
                    "quantity":     data.get("quantity", 1),
                    "unit_cost":    data.get("unit_cost", 0.0),
                    "batch_number": data.get("batch_number", None),
                    "expiry_date":  data.get("expiry_date", None),
                })

    # Fall back to OCR line_items if the LLM returned nothing useful
    if not line_items_src:
        for li in ocr_result.get("line_items", []):
            line_items_src.append({
                "item_name":    li.get("product_name") or li.get("item_name", ""),
                "quantity":     li.get("quantity", 1),
                "unit_cost":    li.get("unit_price") or li.get("unit_cost", 0.0),
                "batch_number": None,
                "expiry_date":  None,
            })

    # Ensure every item has explicit null keys so the form renders them
    normalised: list[dict] = []
    for item in line_items_src:
        normalised.append({
            "item_name":    item.get("item_name", ""),
            "quantity":     item.get("quantity", 1),
            "unit_cost":    float(item.get("unit_cost") or 0.0),
            "batch_number": item.get("batch_number") or None,
            "expiry_date":  item.get("expiry_date") or None,
        })

    return {
        "intent":           "modify_db",
        "target_table":     "batch_inventory",
        "transaction_type": "add",          # default; user can flip to "deduct" in UI
        "data":             normalised,
    }


# ============================================================================
# Chat Handler
# ============================================================================

CHAT_SCHEMAS: dict = {
    "inventory_items": ["item_name", "sku", "quantity", "unit_cost", "reorder_level", "batch_number", "expiry_date"],
    "sale_records": ["item_name", "customer_name", "quantity_sold", "sale_price", "sale_date"],
    "finance_entries": ["entry_type", "amount", "category", "expense_category", "description", "entry_date", "created_at"],
    "hr_employees": ["full_name", "department", "salary", "base_salary", "is_active", "joining_date"],
    "attendance_logs": ["employee_id", "date", "status", "created_at"],
    "leave_requests": ["employee_id", "start_date", "end_date", "reason", "is_paid_leave", "status", "created_at"],
}


def handle_chat(user_input: str, history: list[dict], db_session=None) -> dict:
    """Process a natural-language chat message.

    Returns:
        {
            "intent":       "chat" | "read_db" | "modify_db",
            "response":     str  (markdown text or table),
            "payload":      dict | None,
            "target_table": str | None,
        }
    """
    result = process_chat(user_input, history, CHAT_SCHEMAS, db_session=db_session)
    intent = result.get("intent", "chat")

    # -- Intent: chat --
    if intent == "chat":
        return {
            "intent": "chat",
            "response": result.get("response", "I am not sure how to help."),
            "payload": None,
            "target_table": None,
        }

    # -- Intent: read_db --
    if intent == "read_db":
        payload = result.get("payload", {})
        if isinstance(payload, dict) and payload.get("special_action"):
            return {
                "intent": "read_db",
                "response": "",
                "payload": payload,
                "target_table": None,
            }
        # Advanced payloads: AGGREGATE / GROUP_BY / COMPUTED_AGGREGATE / filtered SELECT
        if isinstance(payload, dict) and payload.get("action") in {
            "SELECT", "AGGREGATE", "GROUP_BY", "COMPUTED_AGGREGATE"
        }:
            adv_result = execute_advanced_query(payload, db_session)
            return {
                "intent":       "read_db",
                "response":     adv_result.get("response", "Query executed."),
                "table_data":   adv_result.get("table_data"),
                "file_url":     None,
                "payload":      None,
                "target_table": payload.get("target_table"),
            }
        table = result.get("target_table", "")
        term = result.get("search_term", "all")
        db_result = execute_read_db(engine, table, term)
        return {
            "intent":       "read_db",
            "response":     db_result["response"],
            "table_data":   db_result.get("table_data"),
            "file_url":     db_result.get("file_url"),
            "payload":      None,
            "target_table": table,
        }

    # -- Intent: open_form --
    if intent == "open_form":
        return {
            "intent":        "open_form",
            "form":          result.get("form", ""),
            "prefilled_data": result.get("prefilled_data", {}),
            "message":       result.get("message", "Opening the form for you."),
            "response":      result.get("message", "Opening the form for you."),
        }

    # -- Intent: modify_db --
    if intent == "modify_db":
        payload = result.get("payload", {})
        if not payload or payload.get("target_table") not in ALLOWED_TABLES:
            return {
                "intent": "chat",
                "response": "I can only modify: " + ", ".join(sorted(ALLOWED_TABLES)) + ".",
                "payload": None,
                "target_table": None,
            }

        tbl = payload["target_table"]
        act = payload.get("action", "INSERT")
        data = payload.get("data", {})

        # Enrich: sales cascade preview
        if tbl == "sale_records" and act == "INSERT":
            # --- Defensive: fix LLM type hallucinations before any int() cast ---
            # If customer_id is a name string, salvage it as customer_name.
            raw_cid = data.get("customer_id")
            if isinstance(raw_cid, str):
                try:
                    data["customer_id"] = int(raw_cid)
                except (ValueError, TypeError):
                    if not data.get("customer_name"):
                        data["customer_name"] = raw_cid
                    data["customer_id"] = None
            # Strip % / $ / , from numeric-ish fields.
            for _f in ("unit_price", "tax_rate", "discount_applied", "discount_pct", "quantity_sold", "sale_price"):
                _v = data.get(_f)
                if isinstance(_v, str):
                    try:
                        data[_f] = float(_v.replace("%", "").replace("$", "").replace(",", "").strip())
                    except (ValueError, TypeError):
                        data[_f] = None
            # --- End defensive block ---
            item_name = data.get("item_name", "")
            try:
                qty_sold = int(data.get("quantity_sold", 0) or 0)
            except (ValueError, TypeError):
                return {
                    "intent": "chat",
                    "response": "I understood the request, but encountered a data formatting error. Let's do this manually.",
                    "payload": None,
                    "target_table": None,
                }
            if item_name and qty_sold > 0:
                pv = preview_sale(item_name, qty_sold)
                if pv["ok"] and pv["preview"]:
                    prev = pv["preview"]
                    payload["data"] = {
                        "item_name":        prev["item_name"],
                        "unit_price":       prev["unit_cost"],
                        "customer_name":    data.get("customer_name") or "",
                        "quantity_sold":    prev["quantity_sold"],
                        "sale_price":       prev["total_amount"],
                        "sale_date":        None,
                        "discount_applied": data.get("discount_applied") or data.get("discount_pct") or 0,
                        "tax_rate":         data.get("tax_rate") or 0,
                    }
                    return {
                        "intent": "modify_db",
                        "response": (
                            "**Sale preview:** "
                            + prev["item_name"] + " x "
                            + str(prev["quantity_sold"])
                            + " @ " + f"{prev['unit_cost']:.2f}"
                            + " = **" + f"{prev['total_amount']:.2f}" + "**\n\n"
                            + "Current stock: " + str(prev["current_stock"])
                            + " -> After sale: " + str(prev["stock_after_sale"])
                            + "\n\nPlease confirm in the form below."
                        ),
                        "payload": payload,
                        "target_table": tbl,
                    }
                else:
                    return {
                        "intent": "chat",
                        "response": pv["message"],
                        "payload": None,
                        "target_table": None,
                    }

        # Enrich: inventory payload (INSERT or UPDATE)
        if tbl == "inventory_items" and act in ("INSERT", "UPDATE"):
            payload = enrich_inventory_payload(payload)
            # _ui_message is always promoted to the top level by enrich_inventory_payload
            ui_msg = payload.get("_ui_message", "")
            # Remove _ui_message from nested data dict to avoid frontend duplication
            if "data" in payload and isinstance(payload["data"], dict):
                payload["data"].pop("_ui_message", None)
            payload["_ui_message"] = ui_msg
            return {
                "intent": "modify_db",
                "response": ui_msg or ("Ready to " + act + " on " + tbl + ". Please review and confirm."),
                "payload": payload,
                "target_table": tbl,
            }

        return {
            "intent": "modify_db",
            "response": "Ready to " + act + " on " + tbl + ". Please review and confirm.",
            "payload": payload,
            "target_table": tbl,
        }

    # Fallback
    return {
        "intent": "chat",
        "response": result.get("response", "I am not sure how to help."),
        "payload": None,
        "target_table": None,
    }


# ============================================================================
# Action Executor
# ============================================================================

def execute_action(payload: list | dict) -> dict:
    """Execute a user-confirmed action payload. Returns {ok, message}."""
    return _db_execute_orm_action(payload)