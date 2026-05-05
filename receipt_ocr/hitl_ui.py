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
            cleaned_actions.append({
                "action": action["action"],
                "target_table": action["target_table"],
                "data": cleaned_data,
            })

    if len(cleaned_actions) == 1:
        return {"ok": True, "payload": cleaned_actions[0]}
    return {"ok": True, "payload": cleaned_actions}