"""
hitl_ui.py - Payload Validation Utilities for SmartBiz AI.

Migrated from Streamlit HITL panel to stateless validation functions.
All streamlit imports and UI widgets have been removed.
The React frontend now handles the HITL UI; this module provides
server-side payload validation used by the FastAPI gateway.

Public API:
    validate_action_payload(payload) -> dict  (validated payload or error)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List

from unit_constants import is_valid_unit, normalize_unit, DEFAULT_UNIT

logger = logging.getLogger(__name__)

# Placeholder substrings that indicate Qwen hallucinated a template value
_PLACEHOLDER_MARKERS = ("{{", "}}", "<date", "[date")


def _is_hallucinated(value: Any) -> bool:
    """Return True if value looks like an LLM placeholder string."""
    if not isinstance(value, str):
        return False
    return any(m in value for m in _PLACEHOLDER_MARKERS)


_TABLE_DATE_FIELD: Dict[str, str] = {
    "hr_employees": "joining_date",
    "finance_entries": "entry_date",
    "sale_records": "sale_date",
}


def _clean_data(target_table: str, action: str, data: dict) -> dict:
    """Sanitise data dict: replace hallucinated dates with now(), strip nulls."""
    cleaned = {}
    date_field = _TABLE_DATE_FIELD.get(target_table)

    for key, value in data.items():
        if _is_hallucinated(value):
            if key == date_field and action.upper() != "DELETE":
                cleaned[key] = datetime.now().isoformat()
            else:
                cleaned[key] = None
        else:
            cleaned[key] = value

    # Inject current datetime for missing date fields on INSERT
    if (
        action.upper() == "INSERT"
        and date_field
        and date_field not in cleaned
    ):
        cleaned[date_field] = datetime.now().isoformat()

    return cleaned


def _validate_business_rules(target_table: str, action: str, data: dict) -> str | None:
    """Return an error message string if *data* violates a business rule, else None.

    This runs BEFORE any DB write so the HITL confirmation modal shows a clean,
    readable message instead of a raw PostgreSQL CHECK-constraint error. It mirrors
    the database constraints added in database_agent.py — defence in depth, not a
    replacement. Numeric parses are guarded: a value that cannot be coerced is left
    for the type-cast / DB layer to reject with its own message.
    """
    if action.upper() == "DELETE":
        return None  # DELETEs don't carry data to validate

    # ── Unit of measure validation ────────────────────────────────────────────
    # Table-agnostic: normalise aliases to canonical form in-place (the same dict
    # flows on to the DB write), reject unknown units, default empty → "pcs".
    if "unit_of_measure" in data:
        raw_unit = (data.get("unit_of_measure") or "").strip()
        if raw_unit:
            normalized = normalize_unit(raw_unit)
            if is_valid_unit(normalized):
                data["unit_of_measure"] = normalized  # normalise in-place
            else:
                return (
                    f"'{raw_unit}' is not a recognized unit. "
                    f"Please use one of: pcs, kg, g, ton, m, m², L, mL, "
                    f"gal, ft, inch, box, pack, dozen, pair, roll, sheet, bag, bundle."
                )
        else:
            data["unit_of_measure"] = DEFAULT_UNIT

    def _num(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    if target_table == "finance_entries":
        entry_type = data.get("entry_type")
        if entry_type and entry_type not in ("REVENUE", "EXPENSE"):
            return f"entry_type must be 'REVENUE' or 'EXPENSE', got: '{entry_type}'"
        amount = _num(data.get("amount"))
        if amount is not None and amount < 0:
            return "Finance entry amount cannot be negative."

    if target_table == "sale_records":
        qty = _num(data.get("quantity_sold"))
        if qty is not None and qty <= 0:
            return "Sale quantity must be greater than zero."
        tax = _num(data.get("tax_rate"))
        if tax is not None and not (0 <= tax <= 100):
            return "Tax rate must be between 0 and 100."
        discount = _num(data.get("discount_applied"))
        if discount is not None and discount < 0:
            return "Discount cannot be negative."

    if target_table in ("inventory_items", "raw_materials"):
        qty = _num(data.get("quantity"))
        if qty is not None and qty < 0:
            return "Inventory quantity cannot be negative."
        cost = _num(data.get("unit_cost"))
        if cost is not None and cost < 0:
            return "Unit cost cannot be negative."

    if target_table == "hr_employees":
        salary = _num(data.get("salary"))
        if salary is not None and salary < 0:
            return "Salary cannot be negative."

    if target_table == "attendance_logs":
        status = data.get("status")
        if status and status not in ("Present", "Absent", "Late", "Leave"):
            return f"Attendance status must be Present, Absent, Late, or Leave. Got: '{status}'"

    if target_table == "leave_requests":
        status = data.get("status")
        if status and status not in ("Pending", "Approved", "Rejected"):
            return f"Leave status must be Pending, Approved, or Rejected. Got: '{status}'"

    if target_table == "bom_items":
        qty = _num(data.get("quantity_per_unit"))
        if qty is not None and qty <= 0:
            return "BOM quantity per unit must be greater than zero."

    return None  # All checks passed


def validate_action_payload(payload: list | dict) -> dict:
    """Validate and clean an action payload from the frontend.

    Returns {"ok": True, "payload": <cleaned>} or {"ok": False, "message": str}.

    Special case: batch_inventory payloads (new OCR format) bypass the
    standard action/target_table/data schema check and are passed through
    as-is after a basic sanity check.
    """
    # ── New OCR batch format: pass through with minimal validation ───────────
    if (
        isinstance(payload, dict)
        and payload.get("target_table") == "batch_inventory"
        and isinstance(payload.get("data"), list)
    ):
        tx = payload.get("transaction_type", "add")
        if tx not in ("add", "deduct"):
            return {"ok": False, "message": f"Invalid transaction_type '{tx}'. Must be 'add' or 'deduct'."}
        return {"ok": True, "payload": payload}

    if isinstance(payload, dict):
        payload = [payload]

    if not isinstance(payload, list) or not payload:
        return {"ok": False, "message": "Empty or invalid payload."}

    cleaned_actions: list[dict] = []

    for i, action in enumerate(payload):
        if not isinstance(action, dict):
            return {"ok": False, "message": "Action[" + str(i) + "] is not a dict."}

        act_verb = (action.get("action") or "").upper()

        # Action-aware required-key validation:
        # UPDATE uses conditions + new_data; INSERT/DELETE use data.
        base_required = {"action", "target_table"}
        if act_verb == "UPDATE":
            required = base_required | {"conditions", "new_data"}
        elif act_verb in ("INSERT", "DELETE"):
            required = base_required | {"data"}
        else:
            required = base_required | {"data"}  # fallback

        if not required.issubset(action.keys()):
            missing = required - action.keys()
            return {"ok": False, "message": "Action[" + str(i) + "] missing keys: " + str(missing)}

        if act_verb not in ("INSERT", "UPDATE", "DELETE"):
            return {
                "ok": False,
                "message": "Action[" + str(i) + "] invalid verb: " + str(action["action"]),
            }

        if act_verb == "UPDATE":
            # For UPDATE: clean new_data, pass through conditions as-is
            cleaned_new_data = _clean_data(
                action["target_table"], action["action"], action.get("new_data", {})
            )
            rule_error = _validate_business_rules(
                action["target_table"], action["action"], cleaned_new_data
            )
            if rule_error:
                return {"ok": False, "message": rule_error}
            cleaned_actions.append({
                "action": action["action"],
                "target_table": action["target_table"],
                "conditions": action.get("conditions", {}),
                "new_data": cleaned_new_data,
            })
        else:
            # For INSERT / DELETE: clean data as before
            cleaned_data = _clean_data(
                action["target_table"], action["action"], action.get("data", {})
            )
            rule_error = _validate_business_rules(
                action["target_table"], action["action"], cleaned_data
            )
            if rule_error:
                return {"ok": False, "message": rule_error}
            cleaned_actions.append({
                "action": action["action"],
                "target_table": action["target_table"],
                "data": cleaned_data,
            })

    if len(cleaned_actions) == 1:
        return {"ok": True, "payload": cleaned_actions[0]}
    return {"ok": True, "payload": cleaned_actions}