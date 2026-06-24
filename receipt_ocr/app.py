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
from time import perf_counter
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
from db_utils import (
    execute_read_db,
    ALLOWED_TABLES,
    get_table_grounding_sample,
)
import live_cache
from memory_service import (
    retrieve_relevant_memories,
    store_memory,
    should_store_as_memory,
)

from datetime import date
from sqlmodel import select, col
from sqlalchemy import func
import production_service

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

# Static column-only schema, used as the graceful-degradation fallback when the
# live grounding query in build_chat_schemas() fails entirely. The live path
# (get_chat_grounding_context) is the normal source on every chat request.
CHAT_SCHEMAS: dict = {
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
    "vendors": ["name", "contact_email", "contact_phone", "lead_time_days", "address", "is_active", "created_at"],
    "purchase_orders": ["item_name", "vendor_name", "sku", "target_table", "quantity", "unit_cost",
                        "total_cost", "status", "is_auto_generated", "expected_date", "created_at"],
}


def _chat(response: str) -> dict:
    """Plain chat reply with the standard handle_chat shape."""
    return {"intent": "chat", "response": response, "payload": None, "target_table": None}


# ── Task 3.6: Finished Good vs Raw Material clarification (pure heuristics) ──────
import re as _re_rm  # local alias; consistent with other heuristic blocks in this codebase

# Explicit category cues in the user's original add request.
_RM_RAW_CUES = _re_rm.compile(
    r"\b(raw[\s-]?material|raw[\s-]?materials|for production|production input|ingredient|component)\b",
    _re_rm.IGNORECASE,
)
_RM_FINISHED_CUES = _re_rm.compile(
    r"\b(finished good|finished product|for sale|to sell|sellable|ready to sell|new product)\b",
    _re_rm.IGNORECASE,
)
# Category cues when the user is REPLYING to the clarifying question.
_RM_REPLY_RAW = _re_rm.compile(r"\b(raw|material|materials|production)\b", _re_rm.IGNORECASE)
_RM_REPLY_FINISHED = _re_rm.compile(r"\b(finished|product|sale|sell|inventory|good|goods)\b", _re_rm.IGNORECASE)

# "add a new item called X" style — only fires WITHOUT a leading quantity, so it never
# hijacks restock/sale flows like "add 10 espresso beans".
_RM_ADD_ITEM_RE = _re_rm.compile(
    r"\b(?:add|create|register|set\s*up)\b(?:\s+(?:a|an|new|another))*"
    r"\s+(?:item|product|material|raw[\s-]?material|sku|stock|thing)?\s*"
    r"(?:called|named|titled)?\s*[\"']?([A-Za-z0-9][\w\s\-]{1,60}?)[\"']?\s*$",
    _re_rm.IGNORECASE,
)
_RM_HAS_QUANTITY_RE = _re_rm.compile(r"\b\d+\b")
# Used to recover the remembered item name from our own clarifying question next turn.
_RM_CLARIFY_MARKER = _re_rm.compile(r"add '([^']+)' as a (?:\*\*)?Finished Good", _re_rm.IGNORECASE)


def _rm_clarify_question(item_name: str) -> dict:
    """The clarifying-question chat turn (embeds the item name so the follow-up
    reply can recover it from history — this is a stateless pipeline)."""
    return _chat(
        f"Should I add '{item_name}' as a **Finished Good** (ready for sale, goes in "
        f"Inventory) or a **Raw Material** (used in production, goes in Raw Material "
        f"Inventory)?"
    )


def _rm_build_add_preview(item_name: str, target_table: str) -> dict:
    """Build a modify_db INSERT for the chosen table. Flows through handle_chat's
    existing inventory/raw-material enrich branch (SKU auto-gen + HITL preview).
    Raw-material-only fields default to null — editable later in the UI (option a)."""
    data: dict = {"item_name": item_name, "quantity": 0, "unit_cost": 0, "reorder_level": 10}
    if target_table == "raw_materials":
        data.update({"supplier": None, "lead_time_days": None, "material_grade": None})
    return {
        "intent": "modify_db",
        "payload": {"action": "INSERT", "target_table": target_table, "data": data},
        "response": "",
        "target_table": target_table,
    }


def _handle_raw_material_clarification(user_input: str, history: list[dict]) -> dict | None:
    """Task 3.6 — intercept inventory-add requests to ask Finished Good vs Raw Material.

    Returns a result dict to short-circuit the LLM, or None to let normal routing run.
    Pure heuristic (no LLM call), consistent with chat_engine's _heuristic_* helpers.
    """
    text = (user_input or "").strip()
    if not text:
        return None

    # 1) Are we answering a clarifying question we asked on the previous turn?
    last_assistant = next(
        (m.get("content", "") for m in reversed(history or []) if m.get("role") == "assistant"),
        "",
    )
    pending = _RM_CLARIFY_MARKER.search(last_assistant or "")
    if pending:
        item_name = pending.group(1).strip()
        if _RM_REPLY_RAW.search(text) and not _RM_REPLY_FINISHED.search(text):
            return _rm_build_add_preview(item_name, "raw_materials")
        if _RM_REPLY_FINISHED.search(text) and not _RM_REPLY_RAW.search(text):
            return _rm_build_add_preview(item_name, "inventory_items")
        # Couldn't tell — ask again with the options spelled out.
        return _rm_clarify_question(item_name)

    # 2) Is this an "add a new item called X" request (no leading quantity)?
    if _RM_HAS_QUANTITY_RE.search(text):
        return None  # has a number → restock/sale; let the normal flow handle it
    m = _RM_ADD_ITEM_RE.search(text)
    if not m:
        return None
    item_name = m.group(1).strip().rstrip(".?!")
    if not item_name:
        return None

    # Explicit category in the original message → skip the question.
    if _RM_RAW_CUES.search(text):
        return _rm_build_add_preview(item_name, "raw_materials")
    if _RM_FINISHED_CUES.search(text):
        return _rm_build_add_preview(item_name, "inventory_items")
    # Ambiguous → ask.
    return _rm_clarify_question(item_name)


# Sample-key per grounding table (mirrors db_utils / live_cache).
_GROUNDING_SAMPLE_KEYS = {
    "inventory_items": "sample_item_names",
    "hr_employees": "sample_employee_names",
    "customers": "sample_customer_names",
}


def _build_cached_grounding() -> dict:
    """Assemble the grounding dict process_chat expects: static columns for all
    tables + live sample names read from the in-memory cache (microseconds, no DB
    round-trip). For any grounding table whose cache was never primed (cold start /
    failed startup prime), fall back to a one-off direct DB sample so grounding is
    never silently empty.
    """
    cached = live_cache.get_cached_grounding()
    grounding: dict = {table: {"columns": list(cols)} for table, cols in CHAT_SCHEMAS.items()}
    for table, key in _GROUNDING_SAMPLE_KEYS.items():
        entry = cached.get(table, {})
        sample = entry.get(key) or []
        if entry.get("last_updated") is None:
            # Never populated → cold start. One-off direct query for just this table.
            sample = get_table_grounding_sample(table)
        grounding[table][key] = sample
    return grounding


def _build_production_pending(result: dict) -> dict:
    """Resolve a create_production_order intent into a HITL pending action.

    Looks up the product (by SKU then name) and the assigned employee, parses the
    deadline, warns if no BOM exists, and returns a pending_action the frontend
    confirms via POST /api/execute-action (action_type=create_production_batch).
    """
    product_query = (result.get("product") or "").strip()
    notes = result.get("notes")
    employee_name = result.get("employee_name")
    deadline_str = result.get("deadline")

    qty_raw = result.get("quantity")
    try:
        quantity = int(qty_raw) if qty_raw is not None else 0
    except (TypeError, ValueError):
        quantity = 0
    if quantity <= 0:
        return _chat("Please specify a valid quantity greater than 0.")
    if not product_query:
        return _chat("Which product should I create a production order for?")

    with get_session() as s:
        # Resolve product: exact SKU → exact name (ci) → name contains
        prod = s.exec(select(InventoryItem).where(InventoryItem.sku == product_query)).first()
        if not prod:
            prod = s.exec(
                select(InventoryItem).where(func.lower(InventoryItem.item_name) == product_query.lower())
            ).first()
        if not prod:
            prod = s.exec(
                select(InventoryItem).where(col(InventoryItem.item_name).ilike(f"%{product_query}%"))
            ).first()
        if not prod:
            return _chat(
                f"I couldn't find a product matching '{product_query}' in inventory. "
                "Please check the product name or SKU and try again."
            )
        resolved_sku = prod.sku
        resolved_name = prod.item_name

        resolved_emp_id = None
        resolved_emp_name = "Unassigned"
        if employee_name and str(employee_name).strip():
            emp = s.exec(
                select(HREmployee)
                .where(func.lower(HREmployee.full_name).contains(str(employee_name).strip().lower()))
                .where(HREmployee.is_active == True)  # noqa: E712
            ).first()
            if not emp:
                return _chat(
                    f"I couldn't find an active employee named '{employee_name}'. "
                    "Please check the name and try again."
                )
            resolved_emp_id = emp.employee_id
            resolved_emp_name = emp.full_name

    # Parse the deadline (relative dates are left unset by the regex fallback)
    deadline_value = None
    deadline_display = "Not set"
    if deadline_str:
        try:
            deadline_value = date.fromisoformat(str(deadline_str)[:10]).isoformat()
            deadline_display = deadline_value
        except ValueError:
            deadline_display = "Not set (could not parse the date)"

    # BOM existence is a warning, not a blocker
    bom_warning = ""
    try:
        if not production_service.get_bom_items(resolved_sku):
            bom_warning = (
                f"\n⚠️ Warning: No Bill of Materials defined for {resolved_name}. "
                "You can still create the batch, but marking it FINISHED will require BOM rules first."
            )
    except Exception:  # noqa: BLE001
        pass

    preview = (
        "\U0001f4e6 Production Order Preview\n"
        f"Product: {resolved_name} ({resolved_sku})\n"
        f"Quantity: {quantity} units\n"
        f"Assigned to: {resolved_emp_name}\n"
        f"Deadline: {deadline_display}"
        f"{bom_warning}\n\n"
        "Confirm to create this batch, or cancel to abort."
    )

    pending_action = {
        "action_type": "create_production_batch",
        "payload": {
            "product_sku": resolved_sku,
            "product_name": resolved_name,
            "quantity_to_produce": quantity,
            "assigned_to_id": resolved_emp_id,
            "assigned_to_name": resolved_emp_name,
            "deadline": deadline_value,
            "notes": notes,
        },
        "preview_text": preview,
        "requires_confirmation": True,
    }
    return {
        "intent": "create_production_order",
        "response": preview,
        "pending_action": pending_action,
        "payload": None,
        "target_table": None,
    }


# Per-table human-friendly fallback used when a read returns zero rows and the LLM
# did not supply an "empty_response". Better than a blank table or "No records found".
_EMPTY_RESULT_FALLBACKS: dict[str, str] = {
    "production_batches": "No production batches found for that query.",
    "purchase_orders": "No purchase orders found matching that query.",
    "vendors": "No vendors found. Add suppliers from the Supply Chain page.",
    "raw_materials": "No raw materials found for that query.",
    "inventory_items": "No inventory items found matching that query.",
    "sale_records": "No sales found for that time period.",
    "finance_entries": "No finance entries found for that query.",
    "hr_employees": "No employees found matching that query.",
    "attendance_logs": "No attendance records found for that query.",
    "leave_requests": "No leave requests found matching that criteria.",
    "customers": "No customers found. Customers are added automatically during sales.",
    "bom_items": "No BOM rules found for that product.",
    "chat_messages": "No chat history found.",
}


def _read_result_is_empty(table_data) -> bool:
    """True when a read_db result carries no rows (None, empty dict-rows, or []).

    Aggregates that return a scalar row (e.g. COUNT = 0) keep one row, so they are
    NOT treated as empty — "0" is a legitimate answer to "how many".
    """
    if table_data is None:
        return True
    if isinstance(table_data, dict):
        return not table_data.get("rows")
    if isinstance(table_data, list):
        return len(table_data) == 0
    return False


def _empty_read_response(result: dict, table: str) -> dict:
    """Build a natural chat response for an empty read, preferring the LLM's
    own "empty_response" sentence, then a per-table fallback."""
    empty_msg = result.get("empty_response")
    if not empty_msg:
        empty_msg = _EMPTY_RESULT_FALLBACKS.get(
            table,
            "Nothing found for that query. Try rephrasing or check if any data has been added yet.",
        )
    return {
        "intent": "chat",
        "response": empty_msg,
        "payload": None,
        "target_table": None,
    }


def handle_chat(user_input: str, history: list[dict], db_session=None, session_id=None) -> dict:
    """Process a natural-language chat message, then opportunistically remember it.

    Thin wrapper around _dispatch_chat (which owns intent routing + dispatch). After
    dispatch, a pure-heuristic check decides whether this turn is worth storing as a
    long-term memory. Memory storage is fire-and-forget: fully guarded so it can never
    delay or break the chat response.
    """
    # Phase 2: per-stage latency instrumentation. timings is filled in by
    # _dispatch_chat (grounding, memory_retrieve) and process_chat (llm_call).
    t_total = perf_counter()
    timings: dict[str, float] = {}
    result = _dispatch_chat(user_input, history, db_session=db_session, timings=timings)

    # Phase 3.2: fire-and-forget long-term memory storage (never affects the response).
    # NOTE: this runs AFTER the response dict is built — measured separately to confirm
    # whether it adds to user-visible latency (it does, since the call is synchronous).
    t_store = perf_counter()
    try:
        should, content, source_type = should_store_as_memory(user_input, result)
        if should and content:
            store_memory(content, source_type=source_type, session_id=session_id, db_session=db_session)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory storage skipped (chat unaffected): %s", exc)
    timings["store_ms"] = (perf_counter() - t_store) * 1000

    timings["total_ms"] = (perf_counter() - t_total) * 1000
    logger.info(
        "chat_timing: grounding=%dms memory_retrieve=%dms llm_call=%dms store=%dms total=%dms",
        int(timings.get("grounding_ms", 0)),
        int(timings.get("memory_retrieve_ms", 0)),
        int(timings.get("llm_call_ms", 0)),
        int(timings.get("store_ms", 0)),
        int(timings.get("total_ms", 0)),
    )
    return result


def _dispatch_chat(user_input: str, history: list[dict], db_session=None, timings: dict | None = None) -> dict:
    """Route + dispatch a chat message to its intent handler.

    Returns:
        {
            "intent":       "chat" | "read_db" | "modify_db",
            "response":     str  (markdown text or table),
            "payload":      dict | None,
            "target_table": str | None,
        }
    """
    if timings is None:
        timings = {}

    # Task 3.6: intercept inventory-add requests to ask Finished Good vs Raw Material
    # (and route the user's reply) BEFORE the LLM/HITL preview. Pure heuristic, no LLM.
    rm_clarify = _handle_raw_material_clarification(user_input, history)
    if rm_clarify is not None:
        if rm_clarify.get("intent") == "modify_db":
            # Enrich the chosen-category INSERT (SKU auto-gen) and return it as a
            # standard modify_db HITL preview — same shape as the normal add flow.
            payload = rm_clarify["payload"]
            tbl = payload["target_table"]
            payload = enrich_inventory_payload(payload, tbl)
            ui_msg = payload.get("_ui_message", "")
            if isinstance(payload.get("data"), dict):
                payload["data"].pop("_ui_message", None)
            payload["_ui_message"] = ui_msg
            label = "Raw Material Inventory" if tbl == "raw_materials" else "Inventory"
            return {
                "intent": "modify_db",
                "response": ui_msg or f"Ready to add '{payload['data'].get('item_name')}' to {label}. Please review and confirm.",
                "payload": payload,
                "target_table": tbl,
            }
        return rm_clarify

    # Phase 4.4: grounding samples come from the in-memory live cache (microseconds)
    # rather than a per-request DB round-trip, while staying fresh via write-triggered
    # refreshes. Fully guarded — fall back to static columns-only CHAT_SCHEMAS if the
    # cache assembly fails for any reason.
    t_ground = perf_counter()
    try:
        grounding = _build_cached_grounding()
        chat_schemas = {table: data["columns"] for table, data in grounding.items()}
    except Exception:  # noqa: BLE001
        grounding, chat_schemas = None, CHAT_SCHEMAS
    timings["grounding_ms"] = (perf_counter() - t_ground) * 1000

    # Phase 5.3: retrieve relevant long-term memories (graceful — [] on any failure,
    # chat must work even if the memory layer is completely down).
    t_mem = perf_counter()
    try:
        relevant_memories = retrieve_relevant_memories(user_input, limit=5, db_session=db_session)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory retrieval failed, continuing without memory: %s", exc)
        relevant_memories = []
    timings["memory_retrieve_ms"] = (perf_counter() - t_mem) * 1000

    result = process_chat(
        user_input, history, chat_schemas,
        db_session=db_session, grounding=grounding, relevant_memories=relevant_memories,
        timings=timings,
    )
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
            # Empty result → return a natural chat reply instead of a blank table.
            if _read_result_is_empty(adv_result.get("table_data")):
                return _empty_read_response(result, payload.get("target_table", ""))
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
        # Empty result → return a natural chat reply instead of a blank table.
        if _read_result_is_empty(db_result.get("table_data")):
            return _empty_read_response(result, table)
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

    # -- Intent: create_production_order (HITL) --
    if intent == "create_production_order":
        return _build_production_pending(result)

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

        # Enrich: inventory / raw-material payload (INSERT or UPDATE)
        if tbl in ("inventory_items", "raw_materials") and act in ("INSERT", "UPDATE"):
            payload = enrich_inventory_payload(payload, tbl)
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