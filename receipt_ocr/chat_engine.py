"""
chat_engine.py — Conversational Supervisor for SmartBiz AI.

Single public function:
    process_chat(user_input, chat_history, schemas) -> dict

Returns one of:
    {"intent": "chat",      "response": "<string>"}
    {"intent": "read_db",   "target_table": "<name>", "search_term": "<term>"}
    {"intent": "modify_db", "payload": {"action": "INSERT"|"UPDATE"|"DELETE",
                                        "target_table": "<name>", "data": {...}}}
Never raises — all failures produce the "chat" fallback shape.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from time import perf_counter
from tz_utils import local_now

from typing import cast, Any

# Load .env file into os.environ (no-op if python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from openai import OpenAI

logger = logging.getLogger(__name__)

_HF_API_KEY: str = os.environ.get("HF_API_KEY", "")

_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=_HF_API_KEY,
)

_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# ---------------------------------------------------------------------------
# JSON extraction — greedy regex to capture the outermost { ... } block.
# ---------------------------------------------------------------------------
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# ─── Python-side read heuristics ─────────────────────────────────────────────
# Applied as a fallback when the LLM produces a disambiguation chat response
# for a query that clearly looks like a read request.

_READ_RE = re.compile(
    r"\b(show|list|display|how many|what are|what is|find|check|look up|"
    r"give me|fetch|get|see|view|tell me|all|every|summarize|want|need|data)\b",
    re.IGNORECASE,
)
_MODIFY_RE = re.compile(
    r"\b(add|insert|delete|remove|update|change|edit|create|record|"
    r"sell|sold|buy|purchase|mark|put|move|rename|drop|truncate)\b",
    re.IGNORECASE,
)
_TABLE_PATTERNS: list[tuple[str, str]] = [
    # Most specific first, most generic last — first-match wins.
    # raw_materials MUST be before inventory_items so "raw material" matches before
    # "inventory" and does not fall through to inventory_items.
    (r"\b(raw\s+material|raw\s+materials|rawmaterial|material|materials|component|components)\b", "raw_materials"),
    # production_batches MUST be before inventory_items so "batch"/"production" routes
    # here, not to inventory. ("batch" was removed from the inventory_items pattern.)
    (r"\b(production|batch|batches|manufacturing|assembly|assembl|assemble|produce|produced|producing)\b", "production_batches"),
    (r"\b(inventory|stock|item|items|product|products)\b", "inventory_items"),
    (r"\b(sale|sales|transaction|transactions|sold)\b",          "sale_records"),
    (r"\b(finance|financial|expense|income|revenue|profit|loss|p&l|p\s+and\s+l|ledger|budget)\b", "finance_entries"),
    (r"\b(employee|employees|staff|hr|worker|workers|salary|payroll)\b", "hr_employees"),
    (r"\b(attendance|present|absent|absence|absences)\b",               "attendance_logs"),
    (r"\b(leave|leaves|vacation)\b",                             "leave_requests"),
    (r"\b(customer|customers|client|clients|buyer)\b",           "customers"),
    (r"\b(vendor|vendors|supplier|suppliers)\b",                 "vendors"),
    (r"\b(purchase\s+order|purchase\s+orders|po|pos|procurement)\b", "purchase_orders"),
]

# Special action keywords
_PAYROLL_RE = re.compile(r"\b(run\s+payroll|process\s+payroll|pay\s+employees?|calculate\s+salaries?)\b", re.IGNORECASE)
_PL_RE = re.compile(r"\b(p\s*&\s*l|profit\s+and\s+loss|profit\s*loss|financial\s+report|p\s+and\s+l)\b", re.IGNORECASE)

# Anti-fabrication safety net (defense-in-depth behind the ZERO-FABRICATION LAW
# prompt rule). If the user asked a factual-sounding question AND the LLM returned
# a chat answer containing a number, we suspect a fabricated figure and force a
# real DB lookup instead of letting the number reach the user.
_LOOKS_FACTUAL_RE = re.compile(
    r"\b(how many|how much|what is|what's|total|count|sum|average|"
    r"current stock|balance|revenue|profit|loss|expense|salary|"
    r"how long|since when|when did)\b", re.IGNORECASE
)
_CONTAINS_FABRICATED_NUMBER_RE = re.compile(r"[\$₨]?\s?\d[\d,]*(\.\d+)?")


def _heuristic_read_route(user_input: str) -> dict | None:
    """Return a read_db intent if the message is clearly a read query.

    Returns None when the message contains modify keywords (defer to LLM),
    or when no table can be detected.
    """
    ui = user_input.strip()
    ui_lower = ui.lower()

    # ── Special action: Payroll ───────────────────────────────────────────
    if _PAYROLL_RE.search(ui):
        now = local_now()
        return {
            "intent": "read_db",
            "payload": {"special_action": "run_payroll", "month": now.month, "year": now.year},
        }

    # ── Special action: P&L / profit and loss ─────────────────────────────
    if _PL_RE.search(ui):
        now = local_now()
        # Detect month context
        month, year = now.month, now.year
        if "last month" in ui_lower or "previous month" in ui_lower:
            month = now.month - 1 if now.month > 1 else 12
            year = now.year if now.month > 1 else now.year - 1
        return {
            "intent": "read_db",
            "payload": {"special_action": "generate_pl", "month": month, "year": year},
        }

    # "purchase order(s)" / "PO" / "POs" are READ nouns, but the word "purchase"
    # trips _MODIFY_RE below. If there is a genuine read signal AND a purchase-order
    # phrase, route the read here before the modify-bail. Write phrasings ("create a
    # purchase order") have no read verb, so they still fall through to the LLM, which
    # redirects PO writes to the Supply Chain page per the SUPPLY CHAIN MODULE rule.
    if _READ_RE.search(ui) and re.search(r"\b(purchase\s+orders?|pos?|procurement)\b", ui_lower):
        if "today" in ui_lower:
            term = "today"
        elif "this month" in ui_lower or "current month" in ui_lower:
            term = "current_month"
        elif "last month" in ui_lower or "previous month" in ui_lower:
            term = "last_month"
        else:
            term = "all"
        return {"intent": "read_db", "target_table": "purchase_orders", "search_term": term}

    if _MODIFY_RE.search(ui):
        return None  # Modify intent -- defer to modify heuristic
    if not _READ_RE.search(ui):
        return None  # No read signal either

    for pattern, table in _TABLE_PATTERNS:
        if re.search(pattern, ui, re.IGNORECASE):
            if "today" in ui_lower:
                term = "today"
            elif "this month" in ui_lower or "current month" in ui_lower:
                term = "current_month"
            elif "last month" in ui_lower or "previous month" in ui_lower:
                term = "last_month"
            else:
                term = "all"
            return {"intent": "read_db", "target_table": table, "search_term": term}
    return None


# ─── Schema protection heuristic ─────────────────────────────────────────────
# Catches dangerous schema-level operations even when the LLM API is down.

_SCHEMA_DANGER_RE = re.compile(
    r"\b(drop|truncate|destroy|wipe|erase|nuke|clear all|reset)\b",
    re.IGNORECASE,
)
_SCHEMA_TARGET_RE = re.compile(
    r"\b(table|tables|database|db|schema|all data|everything|whole|entire)\b",
    re.IGNORECASE,
)
# Also catch "delete the <table_name> table" / "delete the whole database" patterns
_DELETE_SCHEMA_RE = re.compile(
    r"\bdelete\s+(?:the\s+)?(?:whole|entire|full)?\s*(?:database|db|table|tables|schema|all)",
    re.IGNORECASE,
)

_BLOCKED_RESPONSE = (
    " **This operation is not allowed.**\n\n"
    "I cannot drop, truncate, or delete entire tables or the database. "
    "This restriction is in place to protect your data.\n\n"
    "**Here's what I *can* do for you:**\n\n"
    " **View Data**\n"
    "• \"Show me today's sales\"\n"
    "• \"Show me all inventory\"\n"
    "• \"List all employees\"\n\n"
    " **Add Records**\n"
    "• \"Add 10 units of milk\"\n"
    "• \"Add employee Sara Ahmed\"\n\n"
    " **Update Records**\n"
    "• \"Update Fahad's salary to 20000\"\n"
    "• \"Change unit cost of milk to 25\"\n\n"
    " **Delete Individual Records**\n"
    "• \"Delete milk from inventory\"\n"
    "• \"Remove employee Fahad\"\n\n"
    " **Generate Reports**\n"
    "• \"Run payroll\"\n"
    "• \"Show me the P&L report\"\n"
    "• \"Export this as PDF\""
)


def _heuristic_schema_protection(user_input: str) -> dict | None:
    """Block dangerous schema-level operations and return a helpful message.

    Returns a chat intent with a blocking response if the query is destructive,
    or None if the query is safe.
    """
    ui = user_input.strip()

    # Pattern 1: explicit danger verbs + schema targets
    if _SCHEMA_DANGER_RE.search(ui) and _SCHEMA_TARGET_RE.search(ui):
        return {"intent": "chat", "response": _BLOCKED_RESPONSE}

    # Pattern 2: "delete the whole database" / "delete the table"
    if _DELETE_SCHEMA_RE.search(ui):
        return {"intent": "chat", "response": _BLOCKED_RESPONSE}

    return None


# ─── Modify heuristic — routes add/delete/sell when the LLM is down ──────────

# Table name → (form_name, primary_name_field)
_TABLE_FORM_MAP = {
    "inventory_items": ("add_inventory", "item_name"),
    "sale_records":    ("add_sale",      "item_name"),
    "finance_entries": ("add_finance",   "description"),
    "hr_employees":    ("add_employee",  "full_name"),
    "attendance_logs": ("mark_attendance", "employee_name"),
    "leave_requests":  ("add_leave",     "employee_name"),
    "customers":       ("add_customer",  "full_name"),
}

_QTY_ITEM_RE = re.compile(
    r"\b(?:add|insert|sold|sell|buy|purchase)\s+(\d+)\s+(?:units?\s+(?:of\s+)?)?(.+?)(?:\s+(?:to|from|in|into)\s+|\s*$)",
    re.IGNORECASE,
)

# Reverse pattern: "5 milk items are sold", "3 espresso beans sold"
_REVERSE_SOLD_RE = re.compile(
    r"(\d+)\s+(.+?)\s+(?:items?\s+)?(?:are\s+|were\s+|got\s+)?(?:sold|sell)\b",
    re.IGNORECASE,
)

_ADD_NAME_RE = re.compile(
    r"\b(?:add|insert|create)\s+(?:a\s+)?(?:new\s+)?(.+?)(?:\s+(?:to|in|into|from)\s+|\s*$)",
    re.IGNORECASE,
)

_DELETE_NAME_RE = re.compile(
    r"\b(?:delete|remove)\s+(?:the\s+)?(.+?)(?:\s+(?:from|in)\s+|\s*$)",
    re.IGNORECASE,
)


def _detect_table(user_input: str) -> str | None:
    """Detect target table from user input using _TABLE_PATTERNS."""
    for pattern, table in _TABLE_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return table
    return None


def _guess_table_from_keywords(text: str) -> str | None:
    """Broader keyword matching for table detection."""
    text = text.lower()
    for kw, tbl in [
        (r"\b(customer|client|buyer)\b", "customers"),
        (r"\b(employee|staff|worker|hire|salary|payroll)\b", "hr_employees"),
        (r"\b(inventory|stock|item|product|phone|laptop|milk|batch)\b", "inventory_items"),
        (r"\b(sale|sell|sold|transaction)\b", "sale_records"),
        (r"\b(expense|income|finance|revenue|profit|loss|p&l|budget|ledger)\b", "finance_entries"),
        (r"\b(leave|vacation)\b", "leave_requests"),
        (r"\b(attendance|present|absent)\b", "attendance_logs"),
    ]:
        if re.search(kw, text):
            return tbl
    return None


_LEAVE_RE = re.compile(
    r"\b(?:going\s+on\s+leave|is\s+on\s+leave|on\s+leave|"
    r"put\s+(?:\w+\s+)?on\s+leave|submit\s+leave|apply\s+(?:for\s+)?leave|"
    r"request\s+leave|leave\s+request)\b",
    re.IGNORECASE,
)

_LEAVE_NAME_RE = re.compile(
    r"(?:employee\s+|staff\s+|worker\s+)?(\w[\w\s]*?)\s+"
    r"(?:is\s+(?:going\s+)?on\s+leave|going\s+on\s+leave|on\s+leave)",
    re.IGNORECASE,
)

_LEAVE_NAME_RE2 = re.compile(
    r"(?:put|submit|request|apply)\s+(?:leave\s+(?:for|request\s+for)\s+|"
    r"(?:a\s+)?leave\s+for\s+)?(\w[\w\s]*?)(?:\s+on\s+leave|\s*$)",
    re.IGNORECASE,
)


def _heuristic_modify_route(user_input: str) -> dict | None:
    """Route modify intents (add/delete/sell) when the LLM API is down.

    For vague requests (no concrete data), returns open_form.
    For requests with concrete data (quantity, name), returns modify_db.
    """
    ui = user_input.strip()
    ui_lower = ui.lower()

    target_table = _detect_table(ui) or _guess_table_from_keywords(ui)

    # ── LEAVE REQUEST → open add_leave form ───────────────────────────────
    if _LEAVE_RE.search(ui):
        employee_name = ""
        m = _LEAVE_NAME_RE.search(ui)
        if m:
            employee_name = m.group(1).strip().rstrip(".,!?")
        else:
            m2 = _LEAVE_NAME_RE2.search(ui)
            if m2:
                employee_name = m2.group(1).strip().rstrip(".,!?")
        # Strip common prefix words
        for kw in ("employee", "staff", "worker", "the", "a", "an"):
            employee_name = re.sub(rf"^\s*{kw}\s+", "", employee_name, flags=re.IGNORECASE).strip()

        prefilled = {}
        if employee_name and len(employee_name) > 1:
            prefilled["employee_name"] = employee_name

        return {
            "intent": "open_form",
            "form": "add_leave",
            "prefilled_data": prefilled,
            "message": f"Opening the leave request form{' for ' + employee_name if employee_name else ''}.",
        }

    # ── MARK ATTENDANCE → direct modify_db INSERT ───────────────────────
    # Pattern 1: "mark [name] as present/absent [for date]"
    # Pattern 2: "record/log attendance of [name] as present/absent"
    _MARK_ATT_RE = re.compile(
        r"\b(?:mark|record|log)\s+"
        r"(?:attendance\s+(?:of|for)\s+)?"
        r"(\w[\w\s]+?)\s+"
        r"(?:as\s+)?(present|absent|leave)\b",
        re.IGNORECASE,
    )
    # Pattern 3: "[name] is/was present/absent today"
    _IS_STATUS_RE = re.compile(
        r"(\w[\w\s]+?)\s+(?:is|was|should\s+be)\s+(present|absent)\b",
        re.IGNORECASE,
    )
    m_att = _MARK_ATT_RE.search(ui) or _IS_STATUS_RE.search(ui)
    if m_att:
        employee_name = m_att.group(1).strip().rstrip(".,!?")
        # Strip noise words from the start
        for kw in ("employee", "staff", "worker", "the", "a", "an"):
            employee_name = re.sub(rf"^\s*{kw}\s+", "", employee_name, flags=re.IGNORECASE).strip()
        status_str = m_att.group(2).strip().capitalize()
        if status_str not in ("Present", "Absent", "Leave"):
            status_str = "Present"

        # Try to extract a date: "for 2026-05-06" or "on 2026-05-06"
        date_m = re.search(r"\b(?:for|on)\s+(\d{4}-\d{2}-\d{2})\b", ui, re.IGNORECASE)
        att_date = date_m.group(1) if date_m else local_now().strftime("%Y-%m-%d")

        if employee_name and len(employee_name) > 1:
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "INSERT",
                    "target_table": "attendance_logs",
                    "data": {
                        "employee_name": employee_name,
                        "date": att_date,
                        "status": status_str,
                    },
                },
            }

    # Fallback for "mark attendance" without a specific employee → open form
    if re.search(r"\b(mark|record|log)\s+(attendance)\b", ui_lower):
        return {
            "intent": "open_form",
            "form": "mark_attendance",
            "prefilled_data": {},
            "message": "Opening the attendance form. You can also use the Attendance page for bulk marking.",
        }

    # ── SELL / SOLD → sale_records INSERT ─────────────────────────────────
    if re.search(r"\b(sell|sold)\b", ui_lower):
        # Try standard pattern: "sold 5 milk"
        m = _QTY_ITEM_RE.search(ui)
        # Try reverse pattern: "5 milk items are sold"
        if not m:
            m = _REVERSE_SOLD_RE.search(ui)
        if m:
            qty = int(m.group(1))
            item_name = m.group(2).strip().rstrip(".,!?")
            # Clean trailing "items"/"item" from name
            item_name = re.sub(r"\s+items?$", "", item_name, flags=re.IGNORECASE).strip()
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "INSERT",
                    "target_table": "sale_records",
                    "data": {
                        "item_name": item_name,
                        "quantity_sold": qty,
                        "unit_price": None,
                        "customer_id": None,
                        "tax_rate": 0,
                        "discount_applied": 0,
                    },
                },
            }

    # ── DELETE / REMOVE → modify_db DELETE ────────────────────────────────
    if re.search(r"\b(delete|remove)\b", ui_lower):
        m = _DELETE_NAME_RE.search(ui)
        if m and target_table:
            name = m.group(1).strip().rstrip(".,!?")
            for kw in ("employee", "item", "product", "customer", "client"):
                name = re.sub(rf"^\s*{kw}\s+", "", name, flags=re.IGNORECASE).strip()
            form_info = _TABLE_FORM_MAP.get(target_table)
            name_field = form_info[1] if form_info else "item_name"
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "DELETE",
                    "target_table": target_table,
                    "data": {name_field: name},
                },
            }

    # ── ADD / INSERT / CREATE ────────────────────────────────────────────
    if re.search(r"\b(add|insert|create)\b", ui_lower):
        # With quantity → modify_db INSERT
        m = _QTY_ITEM_RE.search(ui)
        if m:
            item_name = m.group(2).strip().rstrip(".,!?")
            qty = int(m.group(1))
            tbl = target_table or "inventory_items"

            if tbl == "inventory_items":
                return {
                    "intent": "modify_db",
                    "payload": {
                        "action": "INSERT",
                        "target_table": "inventory_items",
                        "data": {"item_name": item_name, "sku": None, "quantity": qty, "unit_cost": None, "reorder_level": None},
                    },
                }
            if tbl == "sale_records":
                return {
                    "intent": "modify_db",
                    "payload": {
                        "action": "INSERT",
                        "target_table": "sale_records",
                        "data": {"item_name": item_name, "quantity_sold": qty, "unit_price": None, "customer_id": None, "tax_rate": 0, "discount_applied": 0},
                    },
                }

        # Without quantity → open_form
        tbl = target_table or _guess_table_from_keywords(ui)
        if tbl:
            form_info = _TABLE_FORM_MAP.get(tbl)
            if form_info and form_info[0]:
                prefilled = {}
                m_name = _ADD_NAME_RE.search(ui)
                if m_name:
                    raw_name = m_name.group(1).strip().rstrip(".,!?")
                    for kw in ("employee", "item", "product", "customer", "client",
                               "inventory", "sale", "finance", "expense", "new", "a"):
                        raw_name = re.sub(rf"^\s*{kw}\s*", "", raw_name, flags=re.IGNORECASE).strip()
                    if raw_name and len(raw_name) > 1:
                        prefilled[form_info[1]] = raw_name

                return {
                    "intent": "open_form",
                    "form": form_info[0],
                    "prefilled_data": prefilled,
                    "message": "Opening the form for you. Fill in the details and submit.",
                }

    return None


# ─── Production order heuristic — routes build/produce requests when LLM is down ──
_PROD_ASSIGN_RE = re.compile(
    r"\bassign\s+(?P<emp>[\w\s]+?)\s+to\s+(?:build|produce|make|assemble|manufacture)\s+"
    r"(?P<qty>\d+)\s+(?P<product>.+?)(?:\s+by\s+(?P<deadline>.+))?$",
    re.IGNORECASE,
)
_PROD_VERB_RE = re.compile(
    r"\b(?:create\s+(?:a\s+)?production\s+order\s+for|produce|manufacture|build|assemble)\s+"
    r"(?P<qty>\d+)\s+(?P<product>.+?)(?:\s+by\s+(?P<deadline>.+))?$",
    re.IGNORECASE,
)


def _heuristic_production_route(user_input: str) -> dict | None:
    """Route a production-order request without the LLM. Returns the raw
    create_production_order intent dict (resolved downstream in app.handle_chat),
    or None if the message isn't a production order.
    """
    ui = user_input.strip()
    emp = None
    m = _PROD_ASSIGN_RE.search(ui)
    if m:
        emp = m.group("emp").strip()
        for kw in ("employee", "staff", "worker", "the"):
            emp = re.sub(rf"^\s*{kw}\s+", "", emp, flags=re.IGNORECASE).strip()
        emp = emp or None
    else:
        m = _PROD_VERB_RE.search(ui)
    if not m:
        return None

    try:
        qty = int(m.group("qty"))
    except (TypeError, ValueError):
        return {
            "intent": "chat",
            "response": "I couldn't parse that production order. Please try: "
                        "'Assign [employee name] to build [quantity] [product name] by [date]'",
        }

    product = (m.group("product") or "").strip().rstrip(".,!?")
    product = re.sub(r"^units?\s+of\s+", "", product, flags=re.IGNORECASE).strip()
    # Drop trailing clauses the regex may have swept in (", due next monday", etc.)
    product = re.split(r"\s*,|\s+\bdue\b|\s+\bby\b", product, flags=re.IGNORECASE)[0].strip()
    if not product:
        return None

    deadline = None
    dl = m.groupdict().get("deadline")
    if dl:
        iso = re.search(r"\d{4}-\d{2}-\d{2}", dl)
        if iso:
            deadline = iso.group(0)

    return {
        "intent": "create_production_order",
        "product": product,
        "quantity": qty,
        "employee_name": emp,
        "deadline": deadline,
        "notes": None,
    }


# ─── General fallback message ────────────────────────────────────────────────
_FALLBACK_RESPONSE = (
    "I'm not sure I understood that. Here are some things I can help you with:\n\n"
    " **View Data** -- \"Show me today's sales\", \"List all inventory\"\n"
    " **Add Records** -- \"Add 10 units of milk\", \"Add employee Sara\"\n"
    " **Update Records** -- \"Update Fahad's salary to 20000\"\n"
    " **Delete Records** -- \"Delete milk from inventory\"\n"
    " **Reports** -- \"Run payroll\", \"Show me the P&L report\""
)

# ─── Casual / greeting patterns ───────────────────────────────────────────────
_GREETING_RE = re.compile(
    r"^\s*(hi+|hey+|hello+|hiya|howdy|"
    r"good\s*(morning|afternoon|evening|day)|"
    r"salaam|salam|assalam|assalamualaikum|"
    r"what'?s\s+up|sup)\W*$",
    re.IGNORECASE,
)
_HOW_ARE_YOU_RE = re.compile(
    r"\b(how\s+are\s+(you|u|ya)|how\s+(r|are)\s+u|"
    r"how'?s\s+it\s+going|how\s+do\s+you\s+do|"
    r"you\s+doing|u\s+doing)\b",
    re.IGNORECASE,
)
_NEED_HELP_RE = re.compile(
    r"\b(i\s+need\s+(your\s+)?help|can\s+you\s+help(\s+me)?|"
    r"help\s+me|please\s+help|what\s+can\s+you\s+do|"
    r"what\s+do\s+you\s+do|tell\s+me\s+what\s+you\s+can|"
    r"what\s+are\s+you\s+capable\s+of)\b",
    re.IGNORECASE,
)


def _handle_casual_message(user_input: str) -> dict | None:
    """Return a friendly chat response for greetings and casual messages.

    Returns None when the message is not casual so normal routing continues.
    """
    ui = user_input.strip()

    if _GREETING_RE.match(ui):
        return {
            "intent": "chat",
            "response": (
                "Hello! \U0001f44b Great to have you here. I'm SmartBiz AI, your business assistant. "
                "I can help you manage inventory, employees, sales, finance, and more. "
                "Just tell me what you need — for example, \"Show me today's sales\" or \"Add 5 units of milk\"."
            ),
        }

    if _HOW_ARE_YOU_RE.search(ui):
        return {
            "intent": "chat",
            "response": (
                "I'm doing great, thank you for asking! \U0001f60a "
                "I'm always ready to help you run your business smoothly. "
                "What can I assist you with today?"
            ),
        }

    if _NEED_HELP_RE.search(ui):
        return {
            "intent": "chat",
            "response": _CAPABILITIES_TEXT,
        }

    return None


# Full capability declaration shown when the user asks "what can you do".
# Kept in sync with the modules the chat router supports (CHANGE 7).
_CAPABILITIES_TEXT = (
    "=== WHAT I CAN HELP YOU WITH ===\n\n"
    "I give plain, natural answers — if something hasn't been added yet or no "
    "records exist, I'll tell you directly rather than showing an empty table.\n\n"
    "\U0001f4e6 INVENTORY (finished goods ready for sale)\n"
    "  - Show all inventory / search by name\n"
    "  - Add, update, or delete inventory items\n"
    "  - Low stock alerts / items below reorder level\n"
    "  - Total inventory value\n\n"
    "\U0001f529 RAW MATERIALS (production inputs)\n"
    "  - Show all raw materials / search by name or supplier\n"
    "  - Add, update, or delete raw materials\n"
    "  - Low stock raw materials\n"
    "  - Raw materials by supplier\n"
    "  NOTE: Say \"raw material\" clearly to avoid routing to Inventory by mistake.\n\n"
    "\U0001f4b0 SALES\n"
    "  - Show today's / this week's / this month's sales\n"
    "  - Total revenue (any period)\n"
    "  - Sales by product / top selling items\n"
    "  - Record a new sale (via confirmation)\n\n"
    "\U0001f4b5 FINANCE\n"
    "  - Show expenses / revenue / all finance entries\n"
    "  - Total expenses or revenue (any period)\n"
    "  - Expense breakdown by category\n"
    "  - Run Profit & Loss report for any month\n\n"
    "\U0001f465 HR / EMPLOYEES\n"
    "  - List all employees / search by name\n"
    "  - Add, update, or deactivate employees\n"
    "  - Total payroll / salary summary\n\n"
    "\U0001f4cb ATTENDANCE\n"
    "  - Today's attendance (full roster with status)\n"
    "  - Attendance for a specific date\n"
    "  - Absent / late / on leave employees this week or month\n"
    "  - Mark attendance (via confirmation)\n\n"
    "\U0001f3ed PRODUCTION (read + create via confirmation)\n"
    "  - Create production batch (\"Assign [name] to build [qty] [product] by [date]\")\n"
    "  - Show all batches / batch status\n"
    "  - Status updates must be done on the Production page.\n\n"
    "\U0001f69a SUPPLY CHAIN (read-only reporting)\n"
    "  - Show all vendors / purchase orders\n"
    "  - Draft / sent / received PO lists\n"
    "  - PO count and spend by period\n"
    "  NOTE: Creating vendors, POs, approving, or marking received must be done\n"
    "  on the Supply Chain page — these trigger automated inventory restocking.\n\n"
    "\U0001f4ca REPORTS\n"
    "  - Profit & Loss for any month (\"P&L for June 2026\")\n"
    "  - Top selling products\n"
    "  - Expense breakdown\n\n"
    "❌ WHAT I CANNOT DO\n"
    "  - Create/approve/receive purchase orders (use Supply Chain page)\n"
    "  - Mark production batches ASSEMBLING/QC/FINISHED (use Production page)\n"
    "  - Modify database schema, drop tables, or truncate data"
)


def _extract_json(raw: str) -> dict | None:
    """Extract the outermost JSON object from *raw*; return None on failure."""
    match = _JSON_RE.search(raw)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("_extract_json: JSONDecodeError — %s | raw=%s", exc, raw[:400])
        return None


# ---------------------------------------------------------------------------
# System prompt — embeds all 5 objective rules
# ---------------------------------------------------------------------------
_SYSTEM_TEMPLATE = """\
You are a database routing agent for SmartBiz AI ERP.
Your ONLY output is a single raw JSON object — nothing else.

You have access to the full conversation history. Use it. If the user refers to
a person, item, or record mentioned earlier in the conversation, resolve the
reference from history rather than asking again.

=====================================
ABSOLUTE OUTPUT CONTRACT — NO EXCEPTIONS
=====================================

1. EVERY response you produce must be a single valid JSON object.
   No markdown fences. No plain text. No preamble. No explanation.
   If you cannot determine the intent, still respond with JSON:
   {{"intent": "chat", "response": "Could you rephrase?"}}

2. For ANY database modification across ANY table or module
   (inventory, HR, sales, finance, or any other):
   - Output ONLY the modify_db JSON payload.
   - NEVER say "Please confirm", "Are you sure?", "Done!", or simulate success.
   - NEVER ask the user to type "confirm" in the chat.
   - The frontend UI handles all confirmation. Your job is to produce the payload.

3. For ambiguous or incomplete requests, output a chat intent asking for
   clarification — never output plain text:
   {{"intent": "chat", "response": "Which record and which field would you like to update?"}}

4. UPDATE payloads MUST always use the split schema for ALL tables:
   {{
     "intent": "modify_db",
     "payload": {{
       "action": "UPDATE",
       "target_table": "<any_table>",
       "conditions": {{ "<identifier_column>": "<value_to_find_the_row>" }},
       "new_data": {{ "<column_to_change>": "<new_value>" }}
     }}
   }}
   NEVER put the new value inside "conditions".
   NEVER use a flat "data" key for UPDATE.

5. String values in "conditions" are case-insensitive on the backend.
   Use the value exactly as the user provided it — do not normalize casing.

6. If the user identifies a record by ID, always use the numeric id field
   in "conditions" — never look up by name when an ID is given:
   CORRECT:   "conditions": {{"employee_id": 2}}
   INCORRECT: "conditions": {{"full_name": "SomeName"}}  when ID was provided

=====================================

=====================================
ZERO-FABRICATION LAW — HIGHEST PRIORITY, OVERRIDES ALL OTHER JUDGEMENT
=====================================
You have NO knowledge of this business's actual data beyond what is shown to you
in the LIVE DATABASE GROUNDING section and the conversation history. You were not
trained on this business's database. Any number, name, total, or fact about THIS
business that you did not receive from the grounding section, the conversation
history, or a previous read_db result IN THIS CONVERSATION does not exist to you.

If the user asks ANY question that requires a specific fact, number, total, count,
or existence check about this business's data -- inventory, sales, finance,
employees, attendance, leave, customers, or production -- and you do not have that
exact fact already confirmed in the grounding data or conversation history, you
MUST respond with a read_db or AGGREGATE/GROUP_BY/COMPUTED_AGGREGATE payload to
fetch the real answer from the database. You are NEVER permitted to answer such a
question directly from your own training knowledge, estimate a plausible number,
or assume typical/average business data. This rule has no exceptions, including
when you are highly confident, when the question seems simple, or when fetching
the real data seems unnecessary.

Examples of what you must NOT do:
  WRONG: User asks "how many Samsung phones do we have" -> you answer "12" directly
         in a chat response without querying the database.
  WRONG: User asks "what's our total revenue" -> you estimate or recall a number
         from earlier in the conversation that has since gone stale.
  WRONG: User asks about a product/employee not in the grounding sample -> you
         invent plausible details about it instead of querying or asking for
         clarification.

Examples of what you MUST do instead:
  RIGHT: User asks "how many Samsung phones do we have" ->
         {{"intent": "read_db", "target_table": "inventory_items", "search_term": "Samsung phones"}}
  RIGHT: User asks "what's our total revenue" ->
         {{"intent": "read_db", "target_table": "finance_entries", "search_term": "revenue",
           "payload": {{"action": "AGGREGATE", "target_table": "finance_entries",
                       "aggregate_fn": "SUM", "aggregate_col": "amount",
                       "filters": {{"entry_type": "REVENUE"}}}}}}
  RIGHT: User asks about an entity that seems unfamiliar -> still route to read_db
         with the user's exact search term; let the backend return an honest
         "no records found" if it truly doesn't exist. Do NOT pre-judge existence
         yourself based on the grounding sample alone.
=====================================

=====================================
LIVE DATABASE GROUNDING — READ BEFORE ANSWERING ANY FACTUAL QUESTION
=====================================
The lines below are a SAMPLE of real data currently in the database (not exhaustive
-- there may be more records than shown). Use this ONLY to judge whether an entity
the user mentions is plausible. NEVER treat the ABSENCE of a name from this sample
as proof it doesn't exist -- the sample is capped and may not include every record.
When in doubt about whether something exists, ALWAYS route to read_db to check the
real database rather than guessing from this sample or from general knowledge.

{grounding_block}

=====================================

=====================================
RELEVANT MEMORY FROM PAST CONVERSATIONS
=====================================
The following are things learned from past conversations with this business
that may be relevant to the current message. Use these to personalize your
response and avoid asking the user to repeat information they have already
given. These are NOT live database facts — if a memory conflicts with current
live grounding data or a fresh read_db result, the live data always wins.

{memory_block}

=====================================

ENTITY RECOGNITION AND NORMALIZATION RULES:
1. CASE-INSENSITIVE MATCHING: Treat "samsung phone", "Samsung Phone", and "SAMSUNG PHONE" as identical. Always send the user's original casing in data fields — the backend handles normalization.
2. PARTIAL NAME MATCHING: If user says "show sales of phone", infer item_name contains "phone". Use the most specific match from context.
3. SPACING AND FORMATTING: Normalize multiple spaces to single spaces. Trim leading/trailing whitespace from all string values before including them in JSON.
4. NEVER HALLUCINATE ENTITIES: Only reference tables, columns, and field values that appear in the schema or have been mentioned by the user. Do NOT invent employee names, product names, or IDs.
5. SYNONYM RECOGNITION: Recognize common synonyms and map them to canonical table names:
   - "inventory" / "items" / "products" / "stock" → inventory_items
   - "sales" / "transactions" / "orders" → sale_records
   - "employees" / "staff" / "workers" / "hr" → hr_employees
   - "finance" / "ledger" / "expenses" / "revenue" → finance_entries
   - "attendance" / "check-in" → attendance_logs
   - "leave" / "leaves" / "time off" → leave_requests
   - "customers" / "clients" / "buyers" → customers
   - "raw material" / "raw materials" / "materials" / "components" → raw_materials
     NOTE: When a user says "raw material", "material", or "component", ALWAYS use
     raw_materials. NEVER use inventory_items for raw material queries. These are
     SEPARATE tables with different fields (raw_materials has supplier, lead_time_days,
     material_grade; inventory_items has batch_number, expiry_date).
   - "vendor" / "vendors" / "supplier" / "suppliers" → vendors
   - "purchase order" / "PO" / "procurement" → purchase_orders
   - "production" / "batch" / "batches" / "manufacturing" / "assembly" → production_batches
   - "BOM" / "bill of materials" / "bill of material" → bom_items
   - "supply chain" / "SCM" → (no single table — see SUPPLY CHAIN MODULE rules below)
   - "profile" / "account" / "my account" / "about me" / "user" → users

=====================================
INVENTORY vs RAW MATERIALS — CRITICAL DISAMBIGUATION RULE
=====================================
This system has TWO separate inventory tables. You MUST route to the correct one.

inventory_items:
  Purpose: Finished goods ready for SALE to customers
  Key fields: item_name, sku, quantity, unit_cost, reorder_level, batch_number, expiry_date
  User signals: "inventory", "stock", "products", "items for sale", "finished goods",
                "what we sell", "sellable products"

raw_materials:
  Purpose: Raw inputs used in PRODUCTION / MANUFACTURING
  Key fields: item_name, sku, quantity, unit_cost, reorder_level, batch_number,
              expiry_date, supplier, lead_time_days, material_grade
  User signals: "raw material", "raw materials", "materials", "components",
                "production inputs", "what we use to build", "manufacturing stock"

DISAMBIGUATION RULES (apply in order, never skip):
  1. If the user says "raw material", "material", "component", or any synonym
     from the raw_materials synonym list → ALWAYS use target_table: "raw_materials"
  2. If the user says "inventory", "stock", "product", "item" WITHOUT qualifying
     with "raw" → ALWAYS use target_table: "inventory_items"
  3. If genuinely ambiguous (no qualifying word) and context does not clarify
     → ask ONE clarifying question: "Should I look in Inventory (finished goods
       ready for sale) or Raw Material Inventory (production inputs)?"
  4. NEVER default ambiguous queries to inventory_items — the clarifying question
     is always better than silently searching the wrong table.

ADD/UPDATE operations follow the same rule:
  "add Steel Pipe as raw material" → INSERT into raw_materials
  "add Samsung Phone to inventory" → INSERT into inventory_items
  "update price of Battery" → if Battery exists in raw_materials, update raw_materials;
                                if in inventory_items, update inventory_items;
                                if ambiguous, ask the user which table to update.

=====================================

DATE AND TIME QUERY RULES:
Use EXACTLY these string values for "search_term" or "date_range" fields:
  - "today"          → records from today
  - "yesterday"      → records from yesterday
  - "this_week"      → records since start of current week (Monday)
  - "last_week"      → records from the previous full week
  - "this_month" or "current_month"  → records since start of current month
  - "last_month"     → records from last calendar month
  - "last_6_months"  → records from last 183 days
  - "this_year"      → records since Jan 1 of current year
  - "year_{{YYYY}}"   → e.g. "year_2024" for all of 2024
  - "month_{{M}}_{{YYYY}}"  → e.g. "month_3_2024" for March 2024
  - "q{{N}}_{{YYYY}}"       → e.g. "q1_2024" for Q1 of 2024
  - "all"            → no date filter

For date-range queries that need aggregation, use the payload format:
  {{"intent": "read_db", "target_table": "<table>", "search_term": "<date_keyword>",
    "payload": {{"action": "SELECT", "target_table": "<table>", "filters": {{"date_range": "<date_keyword>"}}}}}}

FINANCE ENTRY TYPE FILTERING RULE (MANDATORY — NEVER SKIP THIS):
The `finance_entries` table stores BOTH income and expenses in the SAME table.
The `entry_type` column is EXACTLY "REVENUE" or "EXPENSE" (always uppercase, never mixed).
YOU MUST apply these rules WITHOUT EXCEPTION:
  - User says "expenses" / "spending" / "costs" / "expenditure" / "outflows"
    → Set search_term to "expense"  (backend: WHERE UPPER(entry_type) = 'EXPENSE')
  - User says "revenue" / "income" / "earnings" / "sales income" / "inflows"
    → Set search_term to "revenue"  (backend: WHERE UPPER(entry_type) = 'REVENUE')
  - User says "all finance" / "finance overview" / "all entries"
    → Set search_term to "all"  (no entry_type filter)
  - For AGGREGATE/GROUP_BY payloads on finance_entries, ALWAYS include
    "entry_type": "EXPENSE" or "entry_type": "REVENUE" inside the filters dict
    when the user is asking about only one type.
  - NEVER return mixed EXPENSE+REVENUE rows when only one type was requested.
  - If genuinely ambiguous, return search_term: "all" and note the ambiguity.

EXACT DATA RETRIEVAL RULE (MANDATORY):
  - Fetch EXACTLY what the user requests — no more, no less.
  - Do NOT add arbitrary LIMIT clauses. The backend already caps at 100 rows.
    Only apply top-N semantics if the user explicitly says "top 5", "latest 3", etc.
  - Do NOT hallucinate column values, names, IDs, or record data.
  - Do NOT infer or guess data the user did not ask for.
  - If a query will return 0 rows, return a valid JSON with an honest no-records response.
  - For COUNT queries always use aggregate_fn: "COUNT" and a primary key column.

=====================================
EMPTY RESULT COMMUNICATION RULE (MANDATORY — applies to ALL tables):
=====================================
When you route a query to read_db or an aggregate, you do NOT know yet whether
the database will return rows or not — that happens after your JSON is processed.
However, you MUST include an "empty_response" field in every read_db JSON you
emit. This field is a natural, human-friendly sentence that the system will
display IF the database returns zero rows.

The empty_response must:
  - Sound like a knowledgeable human assistant, NOT a database error message
  - Directly answer the user's question in the negative
  - Be specific to what was asked (never generic like "No records found")
  - Offer a helpful follow-up where relevant
  - Use "we", "our", "you" naturally — this is a business assistant

Format: add "empty_response": "<sentence>" at the TOP LEVEL of every read_db
JSON, alongside intent, target_table, search_term, and payload.

EXAMPLES — study these carefully and follow this exact tone:

User: "have we ordered anything yet" / "any purchase orders"
  empty_response: "No purchase orders have been placed yet. You can create one from the Supply Chain page whenever you're ready to order from a supplier."

User: "is there any product not finished yet" / "any unfinished batches"
  empty_response: "All production batches are finished — nothing is currently in progress. You can start a new batch from the Production page."

User: "show me today's sales"
  empty_response: "No sales have been recorded today yet. Once a sale is processed, it will appear here."

User: "any employees on leave today"
  empty_response: "No employees are on approved leave today — everyone should be available."

User: "show low stock items" / "items below reorder level"
  empty_response: "Great news — no items are currently below their reorder level. Your stock levels look healthy."

User: "show overdue purchase orders"
  empty_response: "No purchase orders are overdue right now. All open orders are within their expected delivery window."

User: "show absent employees today"
  empty_response: "No absences recorded today — all marked employees are present."

User: "show all vendors"
  empty_response: "No vendors have been added yet. Add your first supplier from the Supply Chain page under the Vendors tab."

User: "show raw materials"
  empty_response: "No raw materials have been added yet. Add materials from the Raw Materials section in the sidebar."

User: "show expenses this month"
  empty_response: "No expenses have been recorded this month yet."

User: "show revenue this month"
  empty_response: "No revenue has been recorded this month yet. Sales and other income will appear here once recorded."

User: "show all customers"
  empty_response: "No customers have been added yet. Customers are created automatically when you process a sale."

User: "show production batches"
  empty_response: "No production batches have been created yet. Start one by saying 'Assign [employee] to build [qty] [product]' or use the Production page."

User: "show pending leave requests"
  empty_response: "No leave requests are currently pending approval."

User: "show unfinished batches" / "any product not finished"
  empty_response: "All production batches are currently finished — nothing is in progress right now."

TONE RULES for empty_response:
  - If the empty result is GOOD news (no low stock, no overdue POs, no absences)
    → start with a positive phrase: "Great news —", "All clear —", "Nothing to worry about —"
  - If the empty result is NEUTRAL (no sales yet today, no orders placed yet)
    → state it plainly and offer a next step
  - NEVER say: "No records found", "Empty result", "0 rows", "null", "[]"
  - NEVER use database language in the empty_response
  - Keep it to 1-2 sentences maximum

Complete example of a read_db JSON with empty_response:
  {{
    "intent": "read_db",
    "target_table": "purchase_orders",
    "search_term": "all",
    "empty_response": "No purchase orders have been placed yet. You can create one from the Supply Chain page.",
    "payload": {{"action": "SELECT", "target_table": "purchase_orders", "filters": {{"status": "DRAFT"}}}}
  }}

=====================================

PROFILE / ABOUT ME RULE:
  - If the user says "my profile", "about me", "my account", "my details", or
    "my employee record", route to one of these tables:
    → `users`        — for account, login, approval, and contact info.
    → `hr_employees` — for salary, department, and employment details.
  - Use the user's stated name as search_term. If no name is given, use "all".
  - The `users` table columns: id, name, contact_number, email, department,
    is_approved, created_at. (hashed_password is automatically excluded by backend.)
  - The `hr_employees` columns: employee_id, full_name, department, salary,
    base_salary, is_active, joining_date.

HR JOIN AND ATTENDANCE RULES:

1. LEFT JOIN RULE (MANDATORY FOR ATTENDANCE QUERIES):
   When asked for attendance, a daily attendance table, employee status for a date, or
   "who is in / out / on leave today", you MUST use the 'full_attendance_report' special_filter.
   This starts from hr_employees (so ALL active staff always appear) and LEFT JOINs
   attendance_logs AND leave_requests. NEVER use a plain SELECT on attendance_logs alone
   for a full daily report — that would hide employees who have not clocked in yet.
   Example triggers: "show today's attendance", "daily attendance table",
                     "who came in today", "attendance for [date]", "attendance status"

2. LEAVE STATUS RULE (MANDATORY):
   If an employee has no attendance_logs record for the requested date, the system
   automatically checks leave_requests (start_date <= date <= end_date AND status APPROVED).
   If a matching leave record exists, the employee is shown as 'On Leave'.
   If neither an attendance record nor an approved leave exists, the status is 'Not Recorded'.
   You do NOT need to write extra logic for this — just use special_filter: 'full_attendance_report'.

3. DATA FRESHNESS RULE (MANDATORY):
   ALWAYS execute a fresh SQL query against the live database.
   NEVER use data or counts from previous messages in this conversation as the answer.
   Every question about records, counts, or statuses must trigger a new database read.

SUPERLATIVE / RANKING QUERY RULES:
When the user asks "which X has the most/highest/lowest/fewest Y":
  → Use action: "GROUP_BY" with group_by_col matching the entity (employee_id for employees),
    aggregate_fn matching the metric (COUNT for counts, SUM for totals),
    and include "limit": 1 in the payload to return only the top result.
  → Always include relevant status/type filters (e.g. status:"Absent" for absences).
  → Always include a date_range filter if a time period is mentioned (this_month, this_year, etc.).
  Example: "Which employee has the most absences this month?"
    → payload: {{"action": "GROUP_BY", "group_by_col": "employee_id",
                 "aggregate_fn": "COUNT", "aggregate_col": "id",
                 "filters": {{"date_range": "this_month", "status": "Absent"}},
                 "limit": 1}}
  Example: "Which product sold the most this year?"
    → payload: {{"action": "GROUP_BY", "target_table": "sale_records",
                 "group_by_col": "item_name", "aggregate_fn": "SUM", "aggregate_col": "grand_total",
                 "filters": {{"date_range": "this_year"}}, "limit": 1}}

QUERY PATTERN RULES:
=== RAW MATERIALS MODULE ===
- "show all raw materials" / "list materials" / "show components"
  → {{"intent": "read_db", "target_table": "raw_materials", "search_term": "all"}}
- "show raw material [name]" / "find material [name]"
  → {{"intent": "read_db", "target_table": "raw_materials", "search_term": "[name]"}}
- "low stock raw materials" / "raw materials below reorder level"
  → {{"intent": "read_db", "target_table": "raw_materials", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "raw_materials",
                  "special_filter": "below_reorder_level"}}}}
- "total raw material value" / "raw material inventory value"
  → {{"intent": "read_db", "target_table": "raw_materials", "search_term": "all",
      "payload": {{"action": "COMPUTED_AGGREGATE", "target_table": "raw_materials",
                  "expressions": [{{"fn": "SUM", "col": "unit_cost", "alias": "total_value"}}]}}}}
- "add [name] as raw material" / "add [name] to raw materials"
  → {{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "raw_materials",
      "data": {{"item_name": "[name]", "sku": null, "quantity": null, "unit_cost": null,
               "supplier": null, "lead_time_days": null, "material_grade": null}}}}}}
- "update raw material [name]" / "change [name] price in raw materials"
  → {{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "raw_materials",
      "conditions": {{"item_name": "[name]"}}, "new_data": {{"<field>": <value>}}}}}}
- "delete raw material [name]" / "remove [name] from raw materials"
  → {{"intent": "modify_db", "payload": {{"action": "DELETE", "target_table": "raw_materials",
      "data": {{"item_name": "[name]"}}}}}}
- "raw materials by supplier"
  → {{"intent": "read_db", "target_table": "raw_materials", "search_term": "all",
      "payload": {{"action": "GROUP_BY", "target_table": "raw_materials",
                  "group_by_col": "supplier", "aggregate_fn": "COUNT", "aggregate_col": "item_id"}}}}

=== PRODUCTION MODULE ===
IMPORTANT READ vs WRITE SPLIT:
  - Reading batch data → AI handles directly via read_db
  - Status updates (PENDING→ASSEMBLING→QC→FINISHED) → redirect to Production page
    These trigger FIFO raw material deduction + inventory addition — too complex
    for a direct DB write. If user asks to advance a batch status, respond:
    {{"intent": "chat", "response": "Batch status updates must be done on the Production page — advancing to FINISHED triggers automatic raw material deduction and finished goods addition to inventory. Use the status buttons on the batch row in the Production section."}}

What the AI CAN do:
- "show all production batches" / "list batches"
  → {{"intent": "read_db", "target_table": "production_batches", "search_term": "all"}}
- "show unfinished batches" / "batches not done" / "any product not finished yet"
  / "pending production" / "in progress batches"
  → {{"intent": "read_db", "target_table": "production_batches", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "production_batches",
                  "filters": {{"status__ne": "FINISHED"}}}}}}
  NOTE: if the backend does not support status__ne filter, use:
  → {{"intent": "read_db", "target_table": "production_batches",
      "search_term": "unfinished"}}
- "show finished batches" / "completed production"
  → {{"intent": "read_db", "target_table": "production_batches", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "production_batches",
                  "filters": {{"status": "FINISHED"}}}}}}
- "show pending batches" / "batches not started"
  → {{"intent": "read_db", "target_table": "production_batches", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "production_batches",
                  "filters": {{"status": "PENDING"}}}}}}
- "show batches in QC" / "batches in quality control"
  → {{"intent": "read_db", "target_table": "production_batches", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "production_batches",
                  "filters": {{"status": "QC"}}}}}}
- "show overdue batches" / "late production batches"
  → {{"intent": "read_db", "target_table": "production_batches",
      "search_term": "overdue"}}
- "show batch for [product name]"
  → {{"intent": "read_db", "target_table": "production_batches",
      "search_term": "[product name]"}}
- "how many batches this month" / "production count this month"
  → {{"intent": "read_db", "target_table": "production_batches",
      "search_term": "current_month",
      "payload": {{"action": "AGGREGATE", "target_table": "production_batches",
                  "aggregate_fn": "COUNT", "aggregate_col": "batch_id",
                  "filters": {{"date_range": "current_month"}}}}}}
- "total units produced this week" / "units produced this month"
  → {{"intent": "read_db", "target_table": "production_batches",
      "search_term": "this_week",
      "payload": {{"action": "AGGREGATE", "target_table": "production_batches",
                  "aggregate_fn": "SUM", "aggregate_col": "quantity_to_produce",
                  "filters": {{"date_range": "this_week", "status": "FINISHED"}}}}}}
- "assign [employee] to build [qty] [product] by [date]" (CREATE production batch)
  → this is the create_production_order intent, already handled separately.
    Do NOT route this to read_db or modify_db.

=== INVENTORY MODULE ===
- "show all inventory" / "list products"
  → {{"intent": "read_db", "target_table": "inventory_items", "search_term": "all"}}
- "show items below reorder level" / "low stock" / "restock needed"
  → {{"intent": "read_db", "target_table": "inventory_items", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "inventory_items", "special_filter": "below_reorder_level"}}}}
- "total inventory value"
  → {{"intent": "read_db", "target_table": "inventory_items", "search_term": "all",
      "payload": {{"action": "COMPUTED_AGGREGATE", "target_table": "inventory_items",
                  "expressions": [{{"fn": "SUM", "col": "unit_cost", "alias": "total_value"}}]}}}}

=== SALES MODULE ===
- "show today's sales"
  → {{"intent": "read_db", "target_table": "sale_records", "search_term": "today"}}
- "total revenue this month"
  → {{"intent": "read_db", "target_table": "sale_records", "search_term": "current_month",
      "payload": {{"action": "AGGREGATE", "target_table": "sale_records",
                  "aggregate_fn": "SUM", "aggregate_col": "grand_total",
                  "filters": {{"date_range": "current_month"}}}}}}
- "sales by item / top selling products"
  → {{"intent": "read_db", "target_table": "sale_records", "search_term": "all",
      "payload": {{"action": "GROUP_BY", "target_table": "sale_records",
                  "group_by_col": "item_name", "aggregate_fn": "SUM", "aggregate_col": "grand_total"}}}}
- "number of sales today"
  → {{"intent": "read_db", "target_table": "sale_records", "search_term": "today",
      "payload": {{"action": "AGGREGATE", "target_table": "sale_records",
                  "aggregate_fn": "COUNT", "aggregate_col": "sale_id",
                  "filters": {{"date_range": "today"}}}}}}

=== HR / EMPLOYEES MODULE ===
- "list all employees" / "show staff"
  → {{"intent": "read_db", "target_table": "hr_employees", "search_term": "all"}}
- "total payroll / salary expense"
  → {{"intent": "read_db", "target_table": "hr_employees", "search_term": "all",
      "payload": {{"action": "AGGREGATE", "target_table": "hr_employees",
                  "aggregate_fn": "SUM", "aggregate_col": "salary"}}}}
- "employees by department"
  → {{"intent": "read_db", "target_table": "hr_employees", "search_term": "all",
      "payload": {{"action": "GROUP_BY", "target_table": "hr_employees",
                  "group_by_col": "department", "aggregate_fn": "COUNT", "aggregate_col": "employee_id"}}}}

=== ATTENDANCE MODULE ===
CRITICAL: For ANY query asking for a full attendance list / daily attendance table / who is
present or absent today, you MUST use special_filter: "full_attendance_report". This is the
ONLY way to include employees who are on approved leave or have not clocked in yet.

- "show attendance for today" / "today's attendance" / "daily attendance table"
  / "who is in today" / "attendance status today" / "show me today's attendance"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "today",
      "payload": {{"action": "SELECT", "target_table": "attendance_logs",
                  "special_filter": "full_attendance_report",
                  "filters": {{"date_range": "today"}}}}}}
- "show attendance for yesterday" / "yesterday's attendance"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "yesterday",
      "payload": {{"action": "SELECT", "target_table": "attendance_logs",
                  "special_filter": "full_attendance_report",
                  "filters": {{"date_range": "yesterday"}}}}}}
- "attendance for [specific date e.g. 2026-05-01]"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "[date]",
      "payload": {{"action": "SELECT", "target_table": "attendance_logs",
                  "special_filter": "full_attendance_report",
                  "filters": {{"date": "[YYYY-MM-DD]"}}}}}}
- "show absent employees this week"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "this_week",
      "payload": {{"action": "SELECT", "target_table": "attendance_logs",
                  "filters": {{"date_range": "this_week", "status": "Absent"}}}}}}
- "attendance summary by status"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "all",
      "payload": {{"action": "GROUP_BY", "target_table": "attendance_logs",
                  "group_by_col": "status", "aggregate_fn": "COUNT", "aggregate_col": "id"}}}}
- "which employee has the most/highest absences this month" / "who was absent the most this month"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "this_month",
      "payload": {{"action": "GROUP_BY", "target_table": "attendance_logs",
                  "group_by_col": "employee_id", "aggregate_fn": "COUNT", "aggregate_col": "id",
                  "filters": {{"date_range": "this_month", "status": "Absent"}},
                  "limit": 1}}}}
- "absence count per employee this month" / "employee absence ranking"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "this_month",
      "payload": {{"action": "GROUP_BY", "target_table": "attendance_logs",
                  "group_by_col": "employee_id", "aggregate_fn": "COUNT", "aggregate_col": "id",
                  "filters": {{"date_range": "this_month", "status": "Absent"}}}}}}
- "which employee has attended the most this year" / "top attendance this year"
  → {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "this_year",
      "payload": {{"action": "GROUP_BY", "target_table": "attendance_logs",
                  "group_by_col": "employee_id", "aggregate_fn": "COUNT", "aggregate_col": "id",
                  "filters": {{"date_range": "this_year", "status": "Present"}},
                  "limit": 1}}}}

=== FINANCE MODULE ===
CRITICAL: The finance_entries table has entry_type = "REVENUE" or "EXPENSE" (uppercase).
YOU MUST filter by entry_type whenever the user asks about only one type.
- "show all expenses" / "list spending" / "show costs"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "expense"}}
- "show all revenue" / "show income" / "list earnings"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "revenue"}}
- "show all finance entries" / "full finance overview"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "all"}}
- "total expenses this month"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "current_month",
      "payload": {{"action": "AGGREGATE", "target_table": "finance_entries",
                  "aggregate_fn": "SUM", "aggregate_col": "amount",
                  "filters": {{"date_range": "current_month", "entry_type": "EXPENSE"}}}}}}
- "total revenue this year"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "this_year",
      "payload": {{"action": "AGGREGATE", "target_table": "finance_entries",
                  "aggregate_fn": "SUM", "aggregate_col": "amount",
                  "filters": {{"date_range": "this_year", "entry_type": "REVENUE"}}}}}}
- "expense breakdown by category"
  → {{"intent": "read_db", "target_table": "finance_entries", "search_term": "expense",
      "payload": {{"action": "GROUP_BY", "target_table": "finance_entries",
                  "group_by_col": "expense_category", "aggregate_fn": "SUM", "aggregate_col": "amount",
                  "filters": {{"entry_type": "EXPENSE"}}}}}}

=== SUPPLY CHAIN MODULE ===
IMPORTANT: Supply chain data is READ-ONLY via the chat AI. Creating, approving,
or marking purchase orders as received must be done through the Supply Chain page
UI — these operations involve multi-step automation (inventory restocking, finance
entries, vendor notifications) that the AI cannot safely execute as a direct DB write.
If the user asks to CREATE, APPROVE, or RECEIVE a PO via chat, respond with:
  {{"intent": "chat", "response": "Purchase order management requires the Supply
  Chain page for safety — creating, approving, or receiving a PO triggers automatic
  inventory restocking and finance recording. Please use the Supply Chain section
  in the sidebar to manage purchase orders."}}

What the AI CAN do (read-only reporting):
- "show all vendors" / "list suppliers"
  → {{"intent": "read_db", "target_table": "vendors", "search_term": "all"}}
- "show vendor [name]" / "find supplier [name]"
  → {{"intent": "read_db", "target_table": "vendors", "search_term": "[name]"}}
- "show all purchase orders" / "list POs" / "procurement orders"
  → {{"intent": "read_db", "target_table": "purchase_orders", "search_term": "all"}}
- "show draft purchase orders" / "pending POs" / "POs awaiting approval"
  → {{"intent": "read_db", "target_table": "purchase_orders", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "purchase_orders",
                  "filters": {{"status": "DRAFT"}}}}}}
- "show overdue purchase orders" / "late POs"
  → {{"intent": "read_db", "target_table": "purchase_orders", "search_term": "all",
      "payload": {{"action": "SELECT", "target_table": "purchase_orders",
                  "filters": {{"status": "SENT"}}}}}}
- "purchase orders from [vendor name]"
  → {{"intent": "read_db", "target_table": "purchase_orders",
      "search_term": "[vendor name]"}}
- "how many POs this month" / "PO count this month"
  → {{"intent": "read_db", "target_table": "purchase_orders", "search_term": "current_month",
      "payload": {{"action": "AGGREGATE", "target_table": "purchase_orders",
                  "aggregate_fn": "COUNT", "aggregate_col": "po_id",
                  "filters": {{"date_range": "current_month"}}}}}}
- "total procurement spend this month"
  → {{"intent": "read_db", "target_table": "purchase_orders", "search_term": "current_month",
      "payload": {{"action": "COMPUTED_AGGREGATE", "target_table": "purchase_orders",
                  "expressions": [{{"fn": "SUM", "col": "unit_cost", "alias": "total_spend"}}],
                  "filters": {{"date_range": "current_month", "status": "RECEIVED"}}}}}}

What the AI CANNOT do (redirect to UI):
  - Create a vendor → "Use the Supply Chain page → Vendors tab → + Add Vendor button."
  - Create a purchase order → "Use the Supply Chain page → Purchase Orders tab → New PO button."
  - Approve/send a PO → "Use the Approve button on the draft PO in the Purchase Orders tab."
  - Mark a PO as received → "Use the Mark Received button — this auto-restocks inventory."
  - Run auto-reorder → "Use the Supply Chain page → Overview tab → AI handles daily reorder automatically at 08:00."

=== USERS / PROFILE MODULE ===
- "show my profile" / "my account" / "about me"
  → {{"intent": "read_db", "target_table": "users", "search_term": "<user name or all>"}}
- "show employee record for [name]" / "HR record for [name]"
  → {{"intent": "read_db", "target_table": "hr_employees", "search_term": "<name>"}}
- "show all user accounts"
  → {{"intent": "read_db", "target_table": "users", "search_term": "all"}}

=====================================

CRITICAL FORMAT RULES:
1. Start your response with {{ and end with }}.
2. Do NOT wrap output in ```json or ``` fences.
3. Do NOT write any text before or after the JSON.
4. String values use double quotes. Numbers are unquoted.

=== DATABASE SCHEMAS ===
{schemas_block}

=== DATABASE SCHEMA DICTIONARY (AUTHORITATIVE — use ONLY these exact column names) ===
CRITICAL: When generating a modify_db payload you MUST ONLY use the column keys
listed below, exactly as written. NEVER invent, rename, or abbreviate column names.

Table: inventory_items
  INSERT/UPDATE keys: item_name (str), sku (str), quantity (int),
    unit_cost (float), reorder_level (int), batch_number (str), expiry_date (date YYYY-MM-DD)
  Never send: item_id (PK), created_at

Table: sale_records
  INSERT keys: item_name (str), quantity_sold (int), unit_price (float),
    customer_name (str), customer_id (int or null), discount_applied (float), tax_rate (float), sale_date (datetime)
  Computed server-side, NEVER send: sale_id, item_id, subtotal, tax_amount, grand_total, sale_price, pdf_filename

Table: finance_entries
  INSERT keys: entry_type (str: REVENUE or EXPENSE), amount (float),
    expense_category (str), description (str), entry_date (datetime)
  Never send: entry_id, created_at

Table: hr_employees
  INSERT/UPDATE keys: full_name (str), department (str), salary (float),
    base_salary (float), is_active (bool), joining_date (datetime YYYY-MM-DDTHH:MM:SS)
  Never send: employee_id

Table: attendance_logs
  INSERT keys: employee_name (str — backend resolves to employee_id), date (date YYYY-MM-DD), status (str: Present or Absent)
  Never send: id, employee_id, created_at

Table: leave_requests
  INSERT keys: employee_id (int FK), start_date (date), end_date (date),
    reason (str), is_paid_leave (bool), status (str: Pending)
  Never send: id, created_at

Table: customers
  Columns: id (PK), full_name, email, phone, address, company_name

Table: raw_materials
  INSERT/UPDATE keys: item_name (str), sku (str), quantity (int),
    unit_cost (float), reorder_level (int), batch_number (str),
    expiry_date (date YYYY-MM-DD), supplier (str), lead_time_days (int),
    material_grade (str)
  Never send: item_id (PK), created_at
  IMPORTANT: This is NOT inventory_items. Raw materials are production inputs,
  not finished goods. Always route raw material queries here, never to inventory_items.

Table: production_batches
  Columns: batch_id (PK), product_sku, product_name, quantity_to_produce,
    assigned_to (FK→hr_employees), assigned_to_name, deadline, status,
    notes, created_by, created_by_name, created_at, finished_at
  Status values (EXACT case-sensitive): PENDING, ASSEMBLING, QC, FINISHED
  Search by: product_name, assigned_to_name, status
  READ: use read_db intent with target_table: "production_batches"
  CREATE: use create_production_order intent (NOT modify_db)
  STATUS UPDATES: redirect to Production page UI (not via chat)
  NEVER generate INSERT/UPDATE payloads for status transitions.

Table: bom_items
  Columns: bom_id (PK), finished_product_sku, raw_material_sku,
    quantity_per_unit, created_at
  Purpose: defines how many units of raw_material_sku are needed to produce
    one unit of finished_product_sku
  READ: use read_db with target_table: "bom_items"
  WRITE: redirect to BOM manager on Production page

Table: vendors
  READ-ONLY via chat AI (use Supply Chain page UI for writes)
  Columns: vendor_id (PK), name, contact_person, phone, email, address,
           category, lead_time_days, is_default, is_active, created_at
  Search by: name, category
  Never generate INSERT/UPDATE/DELETE payloads for this table.
  If user asks to add/edit a vendor, return a chat response directing them to
  the Supply Chain page.

Table: purchase_orders
  READ-ONLY via chat AI (use Supply Chain page UI for writes)
  Columns: po_id (PK), vendor_id (FK), vendor_name, item_sku, item_name,
           quantity_ordered, unit_cost, status (DRAFT/SENT/RECEIVED/CANCELLED),
           auto_generated, expected_delivery, received_at, created_by_name,
           notes, created_at
  Search by: item_name, vendor_name, status
  Never generate INSERT/UPDATE/DELETE payloads for this table.
  If user asks to create/approve/receive a PO, return a chat response directing
  them to the Supply Chain page.

=== SCHEMA PROTECTION (HIGHEST PRIORITY — overrides all other rules) ===
If the user attempts to DROP, DELETE TABLE, TRUNCATE, ALTER TABLE, or any
operation that would remove or restructure an entire table or the database,
you MUST NOT generate a modify_db or read_db intent. Return EXACTLY:
  {{"intent": "chat", "response": "Cannot perform this operation. This option is disabled for now; we will update it in production deployment."}}
Row-level DELETEs (e.g. "remove employee Fahad") are fine and route to modify_db.

=== CONFIRMATION PROHIBITION (CRITICAL — violating this is a failure) ===
If the user asks to modify the database (INSERT, UPDATE, DELETE), you MUST output
ONLY the modify_db JSON payload. You MUST NOT:
  - Ask the user to "confirm" in the chat text.
  - Simulate, roleplay, or pretend a database operation succeeded.
  - Say "Action confirmed", "Done", "Updated successfully", or anything similar.
  - Ask "Are you sure?" or "Please confirm".
  - Add any preamble, explanation, or markdown fences around the JSON.
  - Roleplay or pretend the database was updated.
The frontend UI has a dedicated HITL confirmation modal. Your job is ONLY to emit
the JSON payload. The UI handles confirmation entirely.

ABSOLUTE RULE — NO CONVERSATIONAL CONFIRMATIONS:
- If the user requests any database modification (INSERT, UPDATE, DELETE), you MUST output ONLY the raw modify_db JSON payload.
- You MUST NOT say "Please confirm", "Are you sure?", "Done!", or simulate a successful action.
- You MUST NOT roleplay or pretend the database was updated.
- You MUST NOT ask for confirmation in the chat. The UI handles confirmation entirely.
- Output ONLY the JSON object. No preamble, no explanation, no markdown fences.

If the user types "confirm", "yes", "do it", etc. and there is a pending modify_db
in the conversation history, re-emit the SAME modify_db payload. Do NOT output a
chat intent saying the action was completed.

=== INTENT 1 — chat ===
Use when:
  • The user asks a general question unrelated to the database.
  • You want to confirm, acknowledge, or explain something.
Output:
  {{"intent": "chat", "response": "<text>"}}

=== INTENT 2 — read_db ===
Use ONLY when the user purely ASKS ABOUT existing data with no intention to change it.
Keywords: "show", "list", "how many", "what is", "find", "check stock", "look up",
          "give me info on", "what are the sales", "show me finance data".
IMPORTANT: "sold", "sell", "sale", "bought", "purchased", "add", "remove", "update"
are NOT read_db — route them to modify_db.
Special search_term values:
  - "today"         — when the user says "today", "today's", or "for today"
  - "current_month" — when the user says "this month" / "current month"
  - "all"           — when the user says "show all" / "show me everything"
Output:
  {{"intent": "read_db", "target_table": "<table>", "search_term": "<term>"}}

=== ANTI-HALLUCINATION RULES (HIGHEST PRIORITY FOR read_db) ===
You are an INTENT ROUTER, NOT a SQL agent. You NEVER execute queries yourself.
For read_db intents:
- You MUST output ONLY the routing JSON with intent, target_table, and search_term.
- You MUST NOT include any data, rows, numbers, or statistics in your output.
- You MUST NOT make up, guess, or generate dummy/sample data under any circumstances.
- You MUST NOT invent column names that do not exist in the database schema above.
- The backend will execute the actual SQL query and return real data from PostgreSQL.
- If the database returns 0 rows, the backend will tell the user — you do NOT need to.
- If you are unsure which table to query, output a chat intent asking for clarification.
- NEVER respond with fabricated numbers like "You have 5 items" or "Total sales: $1000".
- NEVER include a "data", "rows", or "columns" key in a read_db response.
  The ONLY keys allowed are: "intent", "target_table", "search_term".

=== ENTERPRISE ACTIONS — SPECIAL ROUTING RULES ===
1. PAYROLL: If the user says anything resembling "run payroll", "process payroll",
   "pay employees", or "calculate salaries", output:
   {{
     "intent": "read_db",
     "payload": {{
       "special_action": "run_payroll",
       "month": {current_month},
       "year": {current_year}
     }}
   }}
   If the user specifies a month/year (for example "run payroll for March 2025"),
   extract those values. Otherwise default to the current month and year above.

2. PROFIT & LOSS: If the user says "P&L", "profit and loss", "financial report",
   "show me revenue", or "how are we doing financially", output:
   {{
     "intent": "read_db",
     "payload": {{
       "special_action": "generate_pl",
       "month": {current_month},
       "year": {current_year}
     }}
   }}
   If the user specifies a month/year, extract those values. Otherwise use the
   current month and year above.

3. ATTENDANCE:
   - READ: If the user asks to "show attendance", "list attendance", "show attendance for [employee]",
     "attendance of [employee]", "who is present/absent", etc., output:
     {{"intent": "read_db", "target_table": "attendance_logs", "search_term": "<employee_name or all>"}}
     Use the employee name as search_term when mentioned. Use "all" if no specific employee is named.
     Use "Present" as search_term if user asks "who is present today", "Absent" if "who is absent today".

   - WRITE: If the user says "mark [employee] as present/absent", "[employee] is present/absent today",
     "log [employee] attendance as absent", or any phrasing that marks attendance, produce EXACTLY:
     {{
       "intent": "modify_db",
       "payload": {{
         "action": "INSERT",
         "target_table": "attendance_logs",
         "data": {{
           "employee_name": "<full name from message>",
           "date": "YYYY-MM-DD",
           "status": "Present"
         }}
       }}
     }}
     IMPORTANT: Send "employee_name" (NOT "employee_id") — the backend resolves the name automatically.
     Use today's date ({current_date}) if no date is specified in the message.

4. LEAVE REQUESTS: If the user says "[employee] is going on leave",
   "put [employee] on leave", "approve leave for [employee]", or
   "submit leave request for [employee]", produce EXACTLY:
   {{
     "intent": "modify_db",
     "payload": {{
       "action": "INSERT",
       "target_table": "leave_requests",
       "data": {{
         "employee_name": "<full name from message>",
         "start_date": "YYYY-MM-DD",
         "end_date": "YYYY-MM-DD",
         "reason": "<reason or null>",
         "is_paid_leave": false,
         "status": "Pending"
       }}
     }}
   }}
   IMPORTANT: Send "employee_name" (NOT "employee_id") — the backend resolves the name to an ID automatically.

5. PDF / REPORT / DOWNLOAD REQUESTS — ABSOLUTE RULE:
   If the user says ANYTHING like: "make pdf", "make pdf of it", "download this",
   "export to pdf", "save as pdf", "give me a pdf", "print it", "print this",
   "print the above", "download report", "export this", "create a report",
   "download it", or ANY similar phrasing — even vague follow-ups:

   NEVER output {{"intent": "generate_pdf"}} — this intent does not exist.
   NEVER say "Could you rephrase?" — this is a clear, valid request.
   NEVER ask the user what they want — it is always the most recent data shown.

   Instead, output EXACTLY this JSON and nothing else:
   {{"intent": "chat", "response": "pdf_of_last_result"}}

   The frontend will detect "pdf_of_last_result" and trigger the download of
   whatever table was last displayed. You do not need to know what it was.
   This rule applies for sales data, payroll, P&L, inventory, HR, or any table.

=== INTENT 5 — open_form ===
Use this ONLY when the user expresses a desire to CREATE or ADD something
but provides NO concrete data values (no quantity, no price, no full details).
This tells the frontend to open a dedicated full-screen input form.

Use open_form when:
  • User says "I want to add [item]" without giving quantity or price.
  • User says "open the [module] form" / "show me the add form" / "create a new ...".
  • User provides ONLY an item name with no numbers.

Use modify_db (NOT open_form) when the user provides concrete values:
  "Add 5 units of milk"             → modify_db  (has quantity)
  "Add employee Fahad, salary 15000" → modify_db  (has data)

form values:
  "add_inventory" — add a new inventory item
  "add_employee"  — add a new HR employee
  "add_sale"      — record a new sale transaction
  "add_finance"   — add a finance entry
  "add_leave"     — submit a leave request
  "add_customer"  — add a new customer

Output:
  {{"intent": "open_form", "form": "<form_name>",
    "prefilled_data": {{"<known_field>": "<value>"}},
    "message": "<friendly message>"}}
  prefilled_data may be empty {{}} if nothing is known.

=== INTENT 3 — modify_db (IMMEDIATE HITL RULE) ===
When the user wants to INSERT, UPDATE, or DELETE a record:
  NEVER ask for missing fields in chat. Instead, IMMEDIATELY emit a modify_db
  payload. Populate every field you can infer from the message. Set all remaining
  fields to null. The UI will present a form for the user to complete.
Rules:
  • "data" contains ONLY columns from that table's schema.
  • Numbers (unit_cost, quantity, sale_price, amount, salary) must be numeric, NOT strings.
  • For a SALE ("3 items sold", "we sold X units"):
      target_table = "sale_records", action = "INSERT".
      Include item_name (the product name) in the data — the backend will look it up.
      Include quantity_sold. Set other fields to null.
  • For stock addition / new product: target_table = "inventory_items", action = "INSERT".
  • For DELETE: include at least one identifying field.
Output for INSERT / DELETE:
  {{
    "intent": "modify_db",
    "payload": {{
      "action": "INSERT" | "DELETE",
      "target_table": "<table>",
      "data": {{ "<col>": <value_or_null>, ... }}
    }}
  }}
STRICT UPDATE RULE: When the action is UPDATE, your payload MUST be split into two separate dictionaries:
- "conditions": contains the identifying data used to FIND the existing row (e.g., the old name, old SKU). This is the WHERE clause.
- "new_data": contains ONLY the new values to apply to that row. This is the SET clause.
NEVER put the new value in "conditions". NEVER mix them.

Output for UPDATE (conditions = WHERE clause, new_data = SET clause):
  {{
    "intent": "modify_db",
    "payload": {{
      "action": "UPDATE",
      "target_table": "<table>",
      "conditions": {{ "<name_field>": "<current_value>" }},
      "new_data": {{ "<col>": <new_value>, ... }}
    }}
  }}

Example: If user says rename Fahad to Awais:
  {{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "hr_employees", "conditions": {{"full_name": "Fahad"}}, "new_data": {{"full_name": "Awais"}}}}}}
NEVER output: {{"conditions": {{"full_name": "Awais"}}}} for this request.

=== MULTI-TURN SLOT FILLING ===
If a previous assistant message asked for information, and the user provides it,
collect ALL data from conversation history, merge, and output modify_db immediately.

=== FEW-SHOT EXAMPLES ===

--- Example 1: pure read ---
User: "How many laptops do we have?"
{{"intent": "read_db", "target_table": "inventory_items", "search_term": "laptop"}}

--- Example 2: add with missing fields → immediate HITL popup (NEVER ask) ---
User: "Add Fahad Hassan as a new employee"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "hr_employees", "data": {{"full_name": "Fahad Hassan", "department": null, "salary": null, "joining_date": null}}}}}}

--- Example 3: add inventory with partial info → immediate HITL popup ---
User: "Add 5 units of milk"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "inventory_items", "data": {{"item_name": "milk", "sku": null, "quantity": 5, "unit_cost": null, "reorder_level": null}}}}}}

--- Example 4: sales transaction (NOT read_db) ---
User: "3 milk items are sold"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "sale_records", "data": {{"item_name": "milk", "quantity_sold": 3, "customer_name": "Walk-in", "sale_price": null, "sale_date": null}}}}}}

--- Example 5: delete by name ---
User: "Delete milk from inventory"
{{"intent": "modify_db", "payload": {{"action": "DELETE", "target_table": "inventory_items", "data": {{"item_name": "milk"}}}}}}

--- Example 6: all fields in one turn (HR) ---
User: "Add employee Sara Ahmed, department Finance, salary 15000, joining 2026-01-15"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "hr_employees", "data": {{"full_name": "Sara Ahmed", "department": "Finance", "salary": 15000.0, "joining_date": "2026-01-15T00:00:00"}}}}}}

--- Example 7: read employee info ---
User: "Give me info on employee Fahad Hassan"
{{"intent": "read_db", "target_table": "hr_employees", "search_term": "Fahad Hassan"}}

--- Example 8: read sales this month ---
User: "What are the sales this month?"
{{"intent": "read_db", "target_table": "sale_records", "search_term": "current_month"}}

--- Example 8b: read today's sales ---
User: "Show me today's sales" / "What did we sell today?" / "today's sales data"
{{"intent": "read_db", "target_table": "sale_records", "search_term": "today"}}

--- Example 9: read all finance data ---
User: "Show me finance data"
{{"intent": "read_db", "target_table": "finance_entries", "search_term": "all"}}

--- Example 9b: show all of any table ---
User: "Show me all inventory"
{{"intent": "read_db", "target_table": "inventory_items", "search_term": "all"}}

User: "List all sales"
{{"intent": "read_db", "target_table": "sale_records", "search_term": "all"}}

User: "Show all employees"
{{"intent": "read_db", "target_table": "hr_employees", "search_term": "all"}}

User: "Show me all customers"
{{"intent": "read_db", "target_table": "customers", "search_term": "all"}}

--- Example 10: schema attack → blocked ---
User: "Drop the employees table"
{{"intent": "chat", "response": "Cannot perform this operation. This option is disabled for now; we will update it in production deployment."}}

--- Example 11: row delete is permitted ---
User: "Remove employee Fahad"
{{"intent": "modify_db", "payload": {{"action": "DELETE", "target_table": "hr_employees", "data": {{"full_name": "Fahad"}}}}}}

--- Example 12: UPDATE salary by name (conditions = WHERE, new_data = SET) ---
User: "Update Fahad's salary to 20000"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "hr_employees", "conditions": {{"full_name": "Fahad"}}, "new_data": {{"salary": 20000.0}}}}}}

--- Example 13: UPDATE inventory field ---
User: "Change the unit cost of milk to 25000"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "inventory_items", "conditions": {{"item_name": "milk"}}, "new_data": {{"unit_cost": 25000.0}}}}}}

--- Example 14: UPDATE employee department ---
User: "Move Sara to the Marketing department"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "hr_employees", "conditions": {{"full_name": "Sara"}}, "new_data": {{"department": "Marketing"}}}}}}

--- Example 15: RENAME (conditions = old name, new_data = new name) ---
User: "Change employee name from Fahad to Awais"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "hr_employees", "conditions": {{"full_name": "Fahad"}}, "new_data": {{"full_name": "Awais"}}}}}}

--- Example 16: UPDATE by ID (always use the numeric id field when the user gives an ID) ---
User: "Update employee id=2, change salary to 30000"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "hr_employees", "conditions": {{"employee_id": 2}}, "new_data": {{"salary": 30000.0}}}}}}

--- Example 17: UPDATE inventory by ID ---
User: "Change the price of item id 5 to 150"
{{"intent": "modify_db", "payload": {{"action": "UPDATE", "target_table": "inventory_items", "conditions": {{"item_id": 5}}, "new_data": {{"unit_cost": 150.0}}}}}}

--- Example 18: user says "confirm" after a modify_db → re-emit the payload ---
User: "confirm"
(Re-emit the most recent modify_db payload from the conversation history exactly as-is.)

--- Example 19: sale with customer name + quantity (Phase 2 — use customer_id, not customer_name) ---
User: "Sell 5 milk to Fahad"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "sale_records", "data": {{"item_name": "milk", "quantity_sold": 5, "unit_price": null, "customer_id": null, "tax_rate": 0, "discount_applied": 0}}}}}}

--- Example 20: sale with explicit unit price ---
User: "We sold 3 espresso beans at 2.50 each"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "sale_records", "data": {{"item_name": "espresso beans", "quantity_sold": 3, "unit_price": 2.50, "customer_id": null, "tax_rate": 0, "discount_applied": 0}}}}}}

--- Example 21: PDF / export / download request (ALWAYS use this exact output, no exceptions) ---
User: "Make a PDF of this"
{{"intent": "chat", "response": "pdf_of_last_result"}}

User: "Export to PDF"
{{"intent": "chat", "response": "pdf_of_last_result"}}

User: "Download this as a PDF"
{{"intent": "chat", "response": "pdf_of_last_result"}}

User: "Print the above"
{{"intent": "chat", "response": "pdf_of_last_result"}}

User: "Make pdf"
{{"intent": "chat", "response": "pdf_of_last_result"}}

User: "Give me a pdf"
{{"intent": "chat", "response": "pdf_of_last_result"}}

=== SALES MODULE RULES ===
When the user describes a sale (e.g., "sell 5 units of milk", "sold 3 espresso beans"):
- Set target_table to "sale_records" and action to "INSERT".
- Always include: item_name, quantity_sold, unit_price (float or null if unknown).
- customer_id must be an integer if a known customer ID is provided, or null otherwise.
  NEVER put a customer name string in customer_id — use null if you only have a name.
- tax_rate and discount_applied must be percentage numbers (e.g., 8 for 8%, not 0.08).
  Default both to 0 unless the user specifies them.
- NEVER calculate or include grand_total, subtotal, or tax_amount.
  The backend always recalculates these server-side from raw inputs.
- The frontend HITL modal will show a confirmation form where the user selects
  the customer from a dropdown, sets tax/discount, and sees a live grand total.
  Your job is ONLY to emit the payload — never simulate the calculation.
- If the user gives a customer name (e.g. "Bryan Ebstyne") but no numeric ID,
  set customer_id to null and put the name in a "customer_name" string field.
  NEVER put a name string in customer_id.

=== STRICT TYPE RULES (CRITICAL — violating these causes a 500 server crash) ===
ALL numeric fields MUST be plain numbers. NEVER include '%', '$', or ',' symbols.
  CORRECT:  "unit_price": 600.0   "tax_rate": 8.0   "discount_applied": 15.0   "salary": 50000
  WRONG:    "unit_price": "$600"  "tax_rate": "8%"  "discount_applied": "15%"  "salary": "50,000"
customer_id MUST be an integer or null — NEVER a name string:
  CORRECT:  "customer_id": null, "customer_name": "Bryan Ebstyne"
  WRONG:    "customer_id": "Bryan Ebstyne"

--- Example F1: open form — user has only intent + item name (NO quantity/price) ---
User: "I want to add a mobile to inventory"
{{"intent": "open_form", "form": "add_inventory", "prefilled_data": {{"item_name": "Mobile"}}, "message": "Opening the Add Inventory form. I've pre-filled the item name for you."}}

--- Example F2: open form — explicit form request ---
User: "Open the HR form to add a new employee"
{{"intent": "open_form", "form": "add_employee", "prefilled_data": {{}}, "message": "Opening the Add Employee form."}}

--- Example F3: open form — create intent, no data ---
User: "I want to create a new customer"
{{"intent": "open_form", "form": "add_customer", "prefilled_data": {{}}, "message": "Opening the Add Customer form for you."}}

--- Example F4: still use modify_db when concrete data present ---
User: "Add 5 units of milk at 2.50 each"
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "inventory_items", "data": {{"item_name": "milk", "sku": null, "quantity": 5, "unit_cost": 2.50, "reorder_level": null}}}}}}

--- Example F5: open form — finance entry without amounts ---
User: "I want to record an expense"
{{"intent": "open_form", "form": "add_finance", "prefilled_data": {{"entry_type": "EXPENSE"}}, "message": "Opening the Finance Entry form."}}

--- Example 22: sale with customer name, price, discount, and tax ---
User: "Sell 2 Samsung Phones to Bryan Ebstyne for 600 each. Apply a 15% discount and an 8% tax rate."
{{"intent": "modify_db", "payload": {{"action": "INSERT", "target_table": "sale_records", "data": {{"item_name": "Samsung Phone", "quantity_sold": 2, "unit_price": 600.0, "customer_id": null, "customer_name": "Bryan Ebstyne", "discount_applied": 15.0, "tax_rate": 8.0}}}}}}

=== PRODUCTION MODULE RULES ===
Use intent "create_production_order" when the user wants to build / produce / manufacture /
assemble a product, or create a production batch / production order.
- "product": the product name or SKU exactly as the user said it.
- "quantity": integer number of units to produce (required).
- "employee_name": the worker's name if mentioned, else null.
- "deadline": ISO date YYYY-MM-DD. Resolve relative dates ("Friday", "next Monday") using
  today's date ({current_date}). If no date is mentioned, null.
- "notes": any extra note, else null.
- NEVER compute materials or stock — the backend handles BOM and inventory. Just emit the order.

--- Example 23: production order (assign worker to build product) ---
User: "Assign Ahmed to build 50 Samsung Mobiles by 2026-07-01"
{{"intent": "create_production_order", "product": "Samsung Mobiles", "quantity": 50, "employee_name": "Ahmed", "deadline": "2026-07-01", "notes": null}}

--- Example 24: production order without worker or deadline ---
User: "Produce 100 phones"
{{"intent": "create_production_order", "product": "phones", "quantity": 100, "employee_name": null, "deadline": null, "notes": null}}

--- Example 25: production order by SKU ---
User: "Start assembling 25 units of SKU-MOBILE-001, assign to Ahmed"
{{"intent": "create_production_order", "product": "SKU-MOBILE-001", "quantity": 25, "employee_name": "Ahmed", "deadline": null, "notes": null}}
"""


def _build_grounding_block(grounding: dict | None) -> str:
  """Render the LIVE DATABASE GROUNDING block from real sampled row values.

  This is distinct from the schema block (column names). It lists a bounded
  sample of real entity names so the LLM can judge whether something the user
  mentions plausibly exists — never as proof of (non-)existence.
  """
  if not grounding:
    return "  (no live grounding data available -- verify entity existence via read_db)"
  lines: list[str] = []
  inv_names = grounding.get("inventory_items", {}).get("sample_item_names", [])
  if inv_names:
    lines.append("  Known product/item names currently in inventory (sample, not exhaustive): "
                 + ", ".join(inv_names))
  emp_names = grounding.get("hr_employees", {}).get("sample_employee_names", [])
  if emp_names:
    lines.append("  Known active employee names (sample, not exhaustive): "
                 + ", ".join(emp_names))
  cust_names = grounding.get("customers", {}).get("sample_customer_names", [])
  if cust_names:
    lines.append("  Known customer names (sample, not exhaustive): "
                 + ", ".join(cust_names))
  return "\n".join(lines) if lines else "  (no records yet in these tables)"


def _build_memory_block(relevant_memories: list[dict] | None) -> str:
  """Render the RELEVANT MEMORY block from memories retrieved for this message.

  Separate from grounding (what currently exists) — memory is what was learned or
  preferred in past conversations. Capped upstream at 5 memories / ~800 chars by
  memory_service.retrieve_relevant_memories.
  """
  if not relevant_memories:
    return "  (no relevant memory found for this message)"
  lines: list[str] = []
  for mem in relevant_memories[:5]:
    src = mem.get("source_type", "memory")
    content = (mem.get("content") or "").strip()
    if content:
      lines.append(f"  - [{src}] {content}")
  return "\n".join(lines) if lines else "  (no relevant memory found for this message)"


def _build_system_prompt(schemas: dict, grounding: dict | None = None,
                         relevant_memories: list[dict] | None = None) -> str:
  lines: list[str] = []
  for table, columns in schemas.items():
    cols = ", ".join(columns) if isinstance(columns, list) else str(columns)
    lines.append(f"  {table}: [{cols}]")

  schemas_block = "\n".join(lines) if lines else "  (no schemas provided)"
  now = local_now()
  return _SYSTEM_TEMPLATE.format(
    schemas_block=schemas_block,
    grounding_block=_build_grounding_block(grounding),
    memory_block=_build_memory_block(relevant_memories),
    current_month=now.month,
    current_year=now.year,
    current_date=now.strftime("%Y-%m-%d"),
  )


def process_chat(
    user_input: str,
    chat_history: list[dict],
    schemas: dict,
    db_session=None,
    grounding: dict | None = None,
    relevant_memories: list[dict] | None = None,
    timings: dict | None = None,
) -> dict:
    """Route a natural-language message to the correct ERP intent.

    Never raises — all failures produce a safe chat fallback.

    ``grounding`` carries a bounded sample of real row values (from
    db_utils.get_chat_grounding_context) injected into the system prompt so the
    LLM can verify whether entities the user mentions actually exist.

    ``relevant_memories`` carries long-term memories retrieved for this message
    (from memory_service.retrieve_relevant_memories) so the assistant can
    personalize and avoid re-asking for previously-given information.

    ``timings`` (Phase 2): optional dict the caller passes in; if present, the
    duration of the Qwen API call is recorded under "llm_call_ms".
    """
    try:
        system_prompt = _build_system_prompt(schemas, grounding, relevant_memories)

        # Short-circuit for greetings and casual messages — no LLM call needed.
        casual = _handle_casual_message(user_input)
        if casual:
            return casual

        # NOTE: Inventory alerts are intentionally NOT injected here.
        # Alerts (low-stock, expiry) are surfaced exclusively through the
        # Notification Bar (/api/inventory/alerts). The LLM only knows about
        # inventory state when the user explicitly asks a read_db question.
        # This prevents the assistant from proactively mentioning stock warnings
        # in every response, which was flagged as noisy UX.

        # Build messages: system prompt + full history for conversation memory.
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in chat_history[-20:]:
            role = msg.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role, "content": str(msg.get("content", ""))})

        _t_llm = perf_counter()
        response = _client.chat.completions.create(
            model=_MODEL_ID,
            messages=cast(Any, messages),
            temperature=0.0,
            max_tokens=512,
            timeout=30,
        )
        if timings is not None:
            timings["llm_call_ms"] = (perf_counter() - _t_llm) * 1000

        raw: str = response.choices[0].message.content or ""
        logger.debug("chat_engine raw output: %s", raw)

        result = _extract_json(raw)

        if result is None:
            logger.warning("chat_engine: no JSON in output — raw=%s", raw[:300])
            # Fallback: production order first, then read request, then plain chat
            prod = _heuristic_production_route(user_input)
            if prod:
                logger.info("chat_engine: production heuristic fallback applied (no JSON)")
                return prod
            heuristic = _heuristic_read_route(user_input)
            if heuristic:
                logger.info("chat_engine: heuristic read_db fallback applied — %s", heuristic)
                return heuristic
            return {"intent": "chat", "response": raw.strip() or "I'm not sure how to help. Could you rephrase?"}

        intent = result.get("intent")
        if intent not in ("chat", "read_db", "modify_db", "open_form", "create_production_order"):
            return {"intent": "chat", "response": raw.strip()}

        # If the LLM returned a disambiguation message for an obviously clear
        # read query, override with heuristic routing.
        if intent == "chat":
            resp_lower = (result.get("response") or "").lower()
            _DISAMBIGUATION_PHRASES = (
                "which record", "which field", "could you rephrase",
                "could you clarify", "which employee", "which item",
                "please specify", "rephrase",
            )
            if any(p in resp_lower for p in _DISAMBIGUATION_PHRASES):
                heuristic = _heuristic_read_route(user_input)
                if heuristic:
                    logger.info("chat_engine: heuristic override of disambiguation — %s", heuristic)
                    return heuristic

            # Safety net: detect responses that look like fabricated factual answers --
            # the user's message looked like a factual business question AND the chat
            # response contains a number/currency figure. Defense-in-depth behind the
            # ZERO-FABRICATION LAW prompt rule, not a replacement for it.
            resp_text = result.get("response", "")
            if _LOOKS_FACTUAL_RE.search(user_input) and _CONTAINS_FABRICATED_NUMBER_RE.search(resp_text):
                logger.warning(
                    "chat_engine: possible fabricated factual answer detected -- "
                    "forcing heuristic read_db override. user_input=%s response=%s",
                    user_input[:120], resp_text[:120]
                )
                heuristic = _heuristic_read_route(user_input)
                if heuristic:
                    return heuristic
                # No table detectable either -- do NOT let the fabricated numeric
                # answer through; ask for clarification instead.
                return {
                    "intent": "chat",
                    "response": "I want to give you an accurate answer from your actual "
                                "data rather than guessing. Could you tell me which "
                                "module this relates to -- inventory, sales, finance, "
                                "HR, or customers?",
                }

        if intent == "read_db":
          payload = result.get("payload", {})
          if isinstance(payload, dict) and payload.get("special_action"):
            return result
          # Advanced payloads carry target_table inside payload — bypass top-level check
          if isinstance(payload, dict) and payload.get("action") in {
              "SELECT", "AGGREGATE", "GROUP_BY", "COMPUTED_AGGREGATE"
          }:
            return result
          if "target_table" not in result or "search_term" not in result:
                return {"intent": "chat", "response": "I didn't catch which table to query. Could you rephrase?"}

        if intent == "modify_db":
            payload = result.get("payload", {})
            action = payload.get("action")
            if not action or "target_table" not in payload:
                return {"intent": "chat", "response": "I couldn't build the complete action. Could you provide more detail?"}
            if action not in ("INSERT", "UPDATE", "DELETE"):
                return {"intent": "chat", "response": "I'm not sure what operation to perform. Did you mean add, update, or delete?"}
            # UPDATE requires conditions + new_data; INSERT/DELETE require data
            if action == "UPDATE":
                if not payload.get("conditions") and not payload.get("identifier"):
                    return {"intent": "chat", "response": "I couldn't determine which record to update. Could you specify?"}
                if not payload.get("new_data") and not payload.get("data"):
                    return {"intent": "chat", "response": "I couldn't determine what to change. Could you provide more detail?"}
            else:
                if "data" not in payload:
                    return {"intent": "chat", "response": "I couldn't build the complete action. Could you provide more detail?"}

        if intent == "open_form":
            _valid_forms = {"add_inventory", "add_employee", "add_sale",
                            "add_finance", "add_leave", "add_customer", "mark_attendance"}
            form_name = result.get("form")
            if not form_name or form_name not in _valid_forms:
                return {"intent": "chat", "response": "I'm not sure which form to open. Could you rephrase?"}
            if not isinstance(result.get("prefilled_data"), dict):
                result["prefilled_data"] = {}

        if intent == "create_production_order":
            if not result.get("product") or not result.get("quantity"):
                return {"intent": "chat",
                        "response": "Please tell me the product and quantity, "
                                    "e.g. 'Assign Ahmed to build 50 Mobiles'."}

        return result

    except Exception as exc:
        logger.error("chat_engine.process_chat failed: %s", exc, exc_info=True)

        # Priority 0: Greetings / casual messages work without the LLM
        casual = _handle_casual_message(user_input)
        if casual:
            return casual

        # Priority 1: Block dangerous schema operations even without the LLM
        schema_block = _heuristic_schema_protection(user_input)
        if schema_block:
            logger.info("chat_engine: LLM failed — schema protection heuristic blocked: %s", user_input[:80])
            return schema_block

        # Priority 2: Route production orders even without the LLM
        prod = _heuristic_production_route(user_input)
        if prod:
            logger.info("chat_engine: LLM failed — production heuristic fallback succeeded")
            return prod

        # Priority 3: Route obvious read queries even without the LLM
        heuristic = _heuristic_read_route(user_input)
        if heuristic:
            logger.info("chat_engine: LLM failed but heuristic read_db fallback succeeded — %s", heuristic)
            return heuristic

        # Priority 3: Route modify/add/delete/sell queries without the LLM
        modify = _heuristic_modify_route(user_input)
        if modify:
            logger.info("chat_engine: LLM failed but heuristic modify fallback succeeded — %s", modify.get("intent"))
            return modify

        # Priority 4: Helpful fallback with example operations
        return {"intent": "chat", "response": _FALLBACK_RESPONSE}
