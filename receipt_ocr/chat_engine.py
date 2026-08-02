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
import threading
import time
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

import openai  # for openai.APITimeoutError
from openai import OpenAI

logger = logging.getLogger(__name__)

# ── Provider Configuration ─────────────────────────────────────────────
# USE_LOCAL_LLM=false → Groq primary (Llama 3.3-70B, cloud) + Ollama fallback
# USE_LOCAL_LLM=true  → Ollama primary (Qwen 2.5-7B, offline, your 6 GB GPU)
# Even with Groq primary, Ollama is used as an automatic fallback when Groq
# hits its rate limit / quota, so the assistant keeps working offline.
_GROQ_API_KEY: str    = os.environ.get("GROQ_API_KEY", "")
_USE_LOCAL_LLM: bool  = os.environ.get("USE_LOCAL_LLM", "false").lower() == "true"
_OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
_OLLAMA_MODEL: str    = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# NOTE: HF_API_KEY is NOT read here — it is only used by robust_inference.py
# (EasyOCR + LayoutLMv3) and embedding_service.py (sentence-transformers).

# Primary client (Groq cloud or Ollama local based on .env)
if _USE_LOCAL_LLM:
    _client = OpenAI(
        base_url=_OLLAMA_BASE_URL,
        api_key="ollama",
        max_retries=0,   # no retries — one 90s wait beats 3×30s retries
        timeout=90.0,
    )
    _MODEL_ID = _OLLAMA_MODEL
    _LLM_TIMEOUT_SECONDS = 90.0   # single long wait beats 3×30s retries on cold start
    _LLM_MAX_TOKENS = 500
    logger.info("chat_engine: PRIMARY=Ollama model=%s url=%s", _MODEL_ID, _OLLAMA_BASE_URL)
else:
    _client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=_GROQ_API_KEY,
    )
    _MODEL_ID = "llama-3.3-70b-versatile"
    _LLM_TIMEOUT_SECONDS = 10.0
    _LLM_MAX_TOKENS = 700
    logger.info("chat_engine: PRIMARY=Groq model=%s", _MODEL_ID)

# Fallback client (Ollama local — used when Groq hits rate limit or quota)
_ollama_fallback_client = OpenAI(
    base_url=_OLLAMA_BASE_URL,
    api_key="ollama",
    max_retries=0,   # no retries — one 90s wait beats 3×30s retries
    timeout=90.0,
)
_OLLAMA_AVAILABLE: bool = False   # checked at first call


def _check_ollama_available() -> bool:
    """Ping Ollama health endpoint. Returns True if running."""
    global _OLLAMA_AVAILABLE
    try:
        import httpx
        resp = httpx.get(
            _OLLAMA_BASE_URL.replace("/v1", ""),
            timeout=2.0
        )
        _OLLAMA_AVAILABLE = resp.status_code == 200
    except Exception:
        _OLLAMA_AVAILABLE = False
    if not _OLLAMA_AVAILABLE:
        logger.warning(
            "chat_engine: Ollama not reachable at %s — "
            "fallback disabled. Start Ollama for offline support.",
            _OLLAMA_BASE_URL
        )
    else:
        logger.info("chat_engine: Ollama fallback ready at %s", _OLLAMA_BASE_URL)
    return _OLLAMA_AVAILABLE


# Check Ollama on module load (non-blocking)
try:
    _check_ollama_available()
except Exception:
    pass


def _keep_ollama_warm() -> None:
    """
    Send a keep_alive ping to Ollama after a successful response so the model
    stays loaded in memory between requests. Called in a background thread —
    never blocks the response. Best-effort: all errors are silently ignored.
    """
    try:
        import httpx
        base = _OLLAMA_BASE_URL.replace("/v1", "")
        httpx.post(
            f"{base}/api/generate",
            json={"model": _OLLAMA_MODEL, "prompt": "", "keep_alive": "10m"},
            timeout=3.0,
        )
    except Exception:
        pass  # silently ignore — warm-up is best-effort


# ───────────────────────────────────────────────────────────────────────────────
# Circuit breaker for the Qwen LLM API
# ───────────────────────────────────────────────────────────────────────────────
class _CircuitBreaker:
    """Simple circuit breaker for the Qwen LLM API.

    States:
      CLOSED (normal):  LLM calls proceed normally
      OPEN (tripped):   Skip LLM calls, use heuristics directly
      HALF_OPEN:        Try one LLM call to see if service recovered

    The lock is held ONLY while reading/writing the counters — never during the
    LLM call itself — so concurrent requests can't corrupt the failure count.
    """
    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 60.0):
        self._failures       = 0
        self._threshold      = failure_threshold  # trip after N consecutive failures
        self._recovery       = recovery_timeout   # try again after this many seconds
        self._tripped_at: float | None = None
        self._lock           = threading.Lock()

    @property
    def is_open(self) -> bool:
        """Returns True if we should SKIP the LLM call."""
        with self._lock:
            if self._tripped_at is None:
                return False   # CLOSED — normal operation
            if time.time() - self._tripped_at >= self._recovery:
                return False   # HALF_OPEN — let one call through
            return True        # OPEN — skip LLM

    def record_success(self) -> None:
        with self._lock:
            self._failures   = 0
            self._tripped_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._tripped_at = time.time()
                logger.warning(
                    "chat_engine: circuit breaker TRIPPED after %d consecutive LLM failures. "
                    "Heuristic-only mode for %ds.",
                    self._failures, int(self._recovery)
                )

    def state(self) -> dict:
        """Snapshot for the /api/health/llm endpoint."""
        with self._lock:
            tripped = self._tripped_at is not None and (time.time() - self._tripped_at) < self._recovery
            return {
                "circuit_breaker": "open" if tripped else "closed",
                "failure_count": self._failures,
                "tripped_at": (
                    datetime.fromtimestamp(self._tripped_at).isoformat()
                    if self._tripped_at is not None else None
                ),
            }


_llm_breaker = _CircuitBreaker(failure_threshold=5, recovery_timeout=30.0)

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
    # SCM tables come BEFORE inventory_items so "vendor"/"purchase order" match here
    # rather than falling through. (Their keywords don't overlap inventory's, so this
    # only affects first-match ordering for genuine SCM phrasings.)
    (r"\b(vendor|vendors|supplier|suppliers)\b",                 "vendors"),
    (r"\b(purchase\s+order|purchase\s+orders|po\b|pos\b|procurement)\b", "purchase_orders"),
    (r"\b(inventory|stock|item|items|product|products)\b", "inventory_items"),
    (r"\b(sale|sales|transaction|transactions|sold)\b",          "sale_records"),
    (r"\b(finance|financial|expense|expenses|expenditure|spending|income|revenue|revenues|earnings|profit|loss|losses|p&l|p\s+and\s+l|ledger|budget)\b", "finance_entries"),
    (r"\b(employee|employees|staff|hr|worker|workers|salary|payroll)\b", "hr_employees"),
    (r"\b(attendance|present|absent|absence|absences)\b",               "attendance_logs"),
    (r"\b(leave|leaves|vacation)\b",                             "leave_requests"),
    (r"\b(customer|customers|client|clients|buyer)\b",           "customers"),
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

# ── Deterministic sale-command guard ──────────────────────────────────────────
# "sold 12 chairs to Awais" / "sell 5 milk" is an unambiguous WRITE (a sale). The
# LLM occasionally misclassifies these as a read (returning "N records found").
# _SALE_COMMAND_RE recognises the imperative sale shape; _READ_QUESTION_RE guards
# against genuine questions that merely mention selling ("how many were sold?",
# "show me today's sales") so those still route as reads.
_SALE_COMMAND_RE = re.compile(
    r"\b(?:sold|sell)\s+\d+\b|\b\d+\s+[\w\s]+?\s+(?:were\s+|are\s+|got\s+|was\s+)?(?:sold)\b",
    re.IGNORECASE,
)
_READ_QUESTION_RE = re.compile(
    r"\b(what|show|list|how\s+many|how\s+much|which|display|report|did\s+we|"
    r"have\s+we|were\s+there|total|summary)\b",
    re.IGNORECASE,
)


def _heuristic_read_route(user_input: str) -> dict | None:
    """Return a read_db intent if the message is clearly a read query.

    Upgraded to extract named entities as search_term, detect production-batch
    status filters, and attach friendly empty_response / teach_hint text. Returns
    None when the message contains modify keywords (defer to the modify heuristic /
    LLM) or when no table can be detected.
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
        month, year = now.month, now.year
        if "last month" in ui_lower or "previous month" in ui_lower:
            month = now.month - 1 if now.month > 1 else 12
            year = now.year if now.month > 1 else now.year - 1
        # Month name detection: "P&L for June 2026"
        _MONTH_RE = re.compile(
            r"\b(january|february|march|april|may|june|july|august|"
            r"september|october|november|december)\b(?:\s+(\d{4}))?",
            re.IGNORECASE,
        )
        m_month = _MONTH_RE.search(ui)
        if m_month:
            _MONTH_MAP = {
                "january":1,"february":2,"march":3,"april":4,"may":5,"june":6,
                "july":7,"august":8,"september":9,"october":10,"november":11,"december":12
            }
            month = _MONTH_MAP.get(m_month.group(1).lower(), month)
            if m_month.group(2):
                year = int(m_month.group(2))
        return {
            "intent": "read_db",
            "payload": {"special_action": "generate_pl", "month": month, "year": year},
        }

    # ── Supply chain: redirect PO creation to the UI ──────────────────────
    _SCM_CREATE_RE = re.compile(
        r"\b(create|make|place|add|new)\s+(a\s+)?(purchase\s+order|po)\b",
        re.IGNORECASE,
    )
    if _SCM_CREATE_RE.search(ui):
        return {
            "intent": "chat",
            "response": (
                "Purchase orders must be created from the Supply Chain page — "
                "creating one triggers automatic inventory restocking and finance "
                "recording when received. Go to Supply Chain → Purchase Orders → "
                "New PO to create one."
            ),
        }

    # "purchase order(s)" / "PO" / "POs" are READ nouns, but the word "purchase"
    # trips _MODIFY_RE below. A genuine PO *read* (read verb + PO phrase) must be
    # allowed past the modify-bail so it reaches the rich purchase_orders branch.
    # Write phrasings ("create a purchase order") are caught by _SCM_CREATE_RE above.
    is_po_read = bool(
        _READ_RE.search(ui)
        and re.search(r"\b(purchase\s+orders?|pos?|procurement)\b", ui_lower)
    )

    if _MODIFY_RE.search(ui) and not is_po_read:
        return None  # Modify intent -- defer to modify heuristic

    # ── COUNT / "how many" queries ────────────────────────────────────────
    # "how many vendors do we have" reads like a COUNT, not a plain SELECT, so
    # it used to fall through to the LLM ("I didn't catch which table"). Catch it
    # here — BEFORE the _READ_RE gate below, because phrasings like "count of
    # employees" / "total number of inventory items" carry no _READ_RE keyword.
    _COUNT_RE = re.compile(
        r"\b(how many|count|total number|number of|"
        r"how much|quantity of|how many are there)\b",
        re.IGNORECASE,
    )
    # A count phrasing sets want_count and falls through to the rich per-table
    # handlers below (which emit a filtered SELECT with show_count) rather than a
    # bare COUNT(*). This lets "how many purchase orders are received" reach PO
    # status routing, and also lets keyword-less count phrasings ("count of
    # employees") past the _READ_RE gate. Live counts are already intercepted
    # pre-LLM by process_chat's _PRE_COUNT_RE; this is the heuristic fallback.
    want_count = bool(_COUNT_RE.search(ui))

    if not _READ_RE.search(ui) and not want_count:
        return None  # No read signal either

    # ── New module read routes (checked BEFORE the generic table loop so they
    #    are reachable — the words below would otherwise be swallowed by the
    #    _TABLE_PATTERNS match, e.g. "profit"→finance_entries, "batch"→batches). ──

    # ── Executive KPIs / dashboard ───────────────────────────────────────
    if re.search(r"\b(kpi|kpis|dashboard|executive|overview|performance|analytics)\b", ui, re.IGNORECASE):
        return {
            "intent": "read_db",
            "payload": {"special_action": "get_kpis", "range": "month"},
            "empty_response": "No KPI data available yet. Add some sales, inventory, and HR records first.",
        }

    # ── Profit report ────────────────────────────────────────────────────
    if re.search(r"\b(profit\s+report|profit\s+margin|gross\s+profit|earnings|net\s+income)\b", ui, re.IGNORECASE):
        now = local_now()
        return {
            "intent": "read_db",
            "payload": {"special_action": "profit_report", "month": now.month, "year": now.year},
            "empty_response": "No profit data yet. Record some sales first.",
        }

    # ── Batch cost breakdown (before cost-config so "production cost report"
    #    routes here, and before the "batch"→production_batches table match). ──
    if re.search(r"\b(batch\s+cost|cost\s+breakdown|production\s+cost\s+report)\b", ui, re.IGNORECASE):
        return {
            "intent": "read_db",
            "target_table": "batch_cost_breakdowns",
            "search_term": "all",
            "empty_response": "No batch cost breakdowns yet. Complete a production batch first.",
        }

    # ── Cost configuration ───────────────────────────────────────────────
    if re.search(r"\b(cost\s+config|cost\s+configuration|universal\s+cost|production\s+cost|cost\s+setting|overhead|markup|margin\s+setting)\b", ui, re.IGNORECASE):
        return {
            "intent": "read_db",
            "target_table": "product_cost_configs",
            "search_term": "all",
            "empty_response": "No cost configurations set yet. Set one from the Production page.",
        }

    # ── Date term detection ───────────────────────────────────────────────
    if "today" in ui_lower:
        date_term = "today"
    elif "this month" in ui_lower or "current month" in ui_lower:
        date_term = "this_month"
    elif "last month" in ui_lower or "previous month" in ui_lower:
        date_term = "last_month"
    elif "this week" in ui_lower or "last 7 days" in ui_lower:
        date_term = "this_week"
    else:
        date_term = None

    # ── Named month + year detection ─────────────────────────────────────
    # Catches "July", "sales for june", "data of january 2026" — works for ALL
    # table handlers, not just P&L. Only sets date_term when no explicit term
    # (today/this month/…) was already detected above.
    _MONTH_NAME_RE = re.compile(
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\b"
        r"(?:\s+(\d{4}))?",
        re.IGNORECASE,
    )
    _MONTH_NAME_MAP = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
    }
    named_month: int | None = None
    named_year: int | None = None
    _mn = _MONTH_NAME_RE.search(ui)
    if _mn:
        named_month = _MONTH_NAME_MAP.get(_mn.group(1).lower())
        named_year = int(_mn.group(2)) if _mn.group(2) else local_now().year
        if date_term is None and named_month:
            date_term = f"month_{named_month}_{named_year}"

    # ── "till now" / "so far" / "to date" → all-time (no date filter) ─────
    _TILL_NOW_RE = re.compile(
        r"\b(till\s+now|so\s+far|to\s+date|all\s+time|"
        r"till\s+today|up\s+to\s+now|till\s+date)\b",
        re.IGNORECASE,
    )
    if _TILL_NOW_RE.search(ui):
        date_term = None   # explicitly no date filter = all records

    # ── Named entity extraction ───────────────────────────────────────────
    # Extracts the search subject: "show raw material Battery" → "Battery",
    # "show employee Ahmed" → "Ahmed", "find product Samsung" → "Samsung".
    _ENTITY_RE = re.compile(
        r"\b(?:show|find|get|display|list|search|look\s+up|check)\s+"
        r"(?:me\s+)?(?:all\s+)?(?:the\s+)?"
        r"(?:raw\s+material|raw\s+materials|material|employee|product|item|"
        r"customer|vendor|supplier|purchase\s+order|batch|inventory)s?\s+"
        r"(?:named?\s+|called\s+|for\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|\w+)",
        re.IGNORECASE,
    )
    entity_match = _ENTITY_RE.search(ui)
    named_entity = None
    if entity_match:
        candidate = entity_match.group(1).strip()
        # Skip generic words that aren't real entity names (includes the nouns the
        # extractor may accidentally capture, e.g. "show all inventory items").
        _STOP_WORDS = {
            "all", "today", "this", "last", "week", "month", "year",
            "pending", "finished", "active", "overdue", "low", "high",
            "absent", "present", "approved", "rejected",
            "item", "items", "inventory", "product", "products",
            "material", "materials", "employee", "employees",
            "customer", "customers", "vendor", "vendors", "batch", "batches",
        }
        if candidate.lower() not in _STOP_WORDS and len(candidate) > 1:
            named_entity = candidate

    # ── Status filter detection for production batches ────────────────────
    # NOT_FINISHED and OVERDUE are checked BEFORE FINISHED so "not finished" does
    # not get swallowed by the plain "finished" pattern.
    _STATUS_MAP = {
        r"\b(pending|not\s+started)\b": "PENDING",
        r"\b(assembl|in\s+progress|in\s+assembly)\b": "ASSEMBLING",
        r"\bqc\b|quality\s+(check|control)": "QC",
        r"\b(not\s+finished|unfinished|incomplete|active)\b": "NOT_FINISHED",
        r"\b(overdue|late|past\s+deadline)\b": "OVERDUE",
        r"\b(finished|completed|done)\b": "FINISHED",
    }

    # ── Human-friendly period label (reused by sales / finance / PO intros) ─
    if named_month and _mn:
        _period_label = f"for {_mn.group(1).title()} {named_year}"
    elif date_term:
        _period_label = f"for {date_term.replace('_', ' ')}"
    else:
        _period_label = "all time"

    # ── Table matching ────────────────────────────────────────────────────
    for pattern, table in _TABLE_PATTERNS:
        if re.search(pattern, ui, re.IGNORECASE):

            # Production batches: status-aware routing
            if table == "production_batches":
                for status_pat, status_val in _STATUS_MAP.items():
                    if re.search(status_pat, ui, re.IGNORECASE):
                        if status_val == "NOT_FINISHED":
                            return {
                                "intent": "read_db",
                                "target_table": "production_batches",
                                "search_term": "unfinished",
                                "payload": {
                                    "action": "SELECT",
                                    "target_table": "production_batches",
                                    "filters": {"status__ne": "FINISHED"},
                                },
                                "empty_response": (
                                    "All production batches are currently finished — "
                                    "nothing is in progress right now."
                                ),
                            }
                        if status_val == "OVERDUE":
                            return {
                                "intent": "read_db",
                                "target_table": "production_batches",
                                "search_term": "overdue",
                                "empty_response": (
                                    "Great news — no production batches are overdue right now."
                                ),
                            }
                        return {
                            "intent": "read_db",
                            "target_table": "production_batches",
                            "search_term": status_val.lower(),
                            "payload": {
                                "action": "SELECT",
                                "target_table": "production_batches",
                                "filters": {"status": status_val},
                            },
                            "empty_response": (
                                f"No production batches with status '{status_val}' found."
                            ),
                        }
                # No status filter — return all batches
                return {
                    "intent": "read_db",
                    "target_table": "production_batches",
                    "search_term": named_entity or "all",
                    "empty_response": (
                        "No production batches have been created yet. "
                        "Start one by saying 'Assign [employee] to build "
                        "[qty] [product]' or use the Production page."
                    ),
                }

            # Raw materials: named entity aware + teach_hint
            if table == "raw_materials":
                term = named_entity or (date_term if date_term else "all")
                hint = None
                if named_entity:
                    hint = (
                        f"Tip: Searching Raw Material Inventory for '{named_entity}'. "
                        f"If this is a finished product, try: 'show inventory {named_entity}'"
                    )
                return {
                    "intent": "read_db",
                    "target_table": "raw_materials",
                    "search_term": term,
                    "empty_response": (
                        f"No raw materials found{' matching ' + named_entity if named_entity else ''}. "
                        "Add materials from the Raw Materials section in the sidebar."
                    ),
                    **({"teach_hint": hint} if hint else {}),
                }

            # Inventory: named entity aware + teach_hint for raw material confusion
            if table == "inventory_items":
                term = named_entity or (date_term if date_term else "all")
                hint = None
                if named_entity:
                    _RAW_KEYWORDS = {
                        "battery","screen","glass","chassis","wire","cable",
                        "chip","component","material","raw","sheet","plate",
                        "pipe","rod","bolt","screw","steel","iron","copper",
                    }
                    if named_entity.lower() in _RAW_KEYWORDS or any(
                        k in named_entity.lower() for k in _RAW_KEYWORDS
                    ):
                        hint = (
                            f"Tip: '{named_entity}' sounds like a raw material. "
                            f"Try: 'show raw material {named_entity}'"
                        )
                return {
                    "intent": "read_db",
                    "target_table": "inventory_items",
                    "search_term": term,
                    "empty_response": (
                        f"No inventory items found"
                        f"{' matching ' + named_entity if named_entity else ''}. "
                        "Add products from the Inventory section."
                    ),
                    **({"teach_hint": hint} if hint else {}),
                }

            # Vendors: active/inactive filter, friendly intro
            if table == "vendors":
                _v_filters: dict = {}
                if re.search(r"\b(active|enabled)\b", ui, re.IGNORECASE):
                    _v_filters["is_active"] = "true"
                elif re.search(r"\b(inactive|disabled)\b", ui, re.IGNORECASE):
                    _v_filters["is_active"] = "false"
                _v_empty = "No vendors found. Add one from the Supply Chain page under the Vendors tab."
                if _v_filters:
                    return {
                        "intent": "read_db",
                        "target_table": "vendors",
                        "search_term": named_entity or "all",
                        "payload": {
                            "action": "SELECT",
                            "target_table": "vendors",
                            "filters": _v_filters,
                            "friendly_intro": "Here are your vendors.",
                            "show_count": want_count,
                        },
                        "empty_response": _v_empty,
                    }
                return {
                    "intent": "read_db",
                    "target_table": "vendors",
                    "search_term": named_entity or "all",
                    "empty_response": _v_empty,
                }

            # Purchase orders: status + date filter, friendly intro
            if table == "purchase_orders":
                _po_filters: dict = {}
                if date_term:
                    _po_filters["date_range"] = date_term
                # "not received" (outstanding) is checked before plain statuses so it
                # is not swallowed by the "received" pattern.
                _not_received = bool(re.search(
                    r"\b(not\s+received|unreceived|outstanding|pending\s+delivery)\b",
                    ui, re.IGNORECASE))
                _po_status = None
                if not _not_received:
                    _po_status_map = [
                        (r"\b(received|delivered|completed)\b", "RECEIVED"),
                        (r"\b(sent|dispatched|issued)\b",       "SENT"),
                        (r"\b(cancelled|canceled)\b",           "CANCELLED"),
                        (r"\b(draft|pending|not\s+sent)\b",     "DRAFT"),
                    ]
                    for _pat, _st in _po_status_map:
                        if re.search(_pat, ui, re.IGNORECASE):
                            _po_status = _st
                            break
                if _po_status:
                    _po_filters["status"] = _po_status
                elif _not_received:
                    # everything except RECEIVED
                    _po_filters["status__ne"] = "RECEIVED"

                _status_label = _po_status or ("not received" if _not_received else "all")
                _po_period = _period_label if _period_label != "all time" else ""
                _friendly = (
                    f"Here are your **{_status_label}** purchase orders"
                    + (f" {_po_period}" if _po_period else "")
                    + "."
                )
                return {
                    "intent": "read_db",
                    "target_table": "purchase_orders",
                    "search_term": _po_status or "all",
                    "payload": {
                        "action": "SELECT",
                        "target_table": "purchase_orders",
                        "filters": _po_filters,
                        "friendly_intro": _friendly,
                        "show_count": want_count,
                    },
                    "empty_response": (
                        f"No {_status_label.lower()} purchase orders found"
                        + (f" {_po_period}" if _po_period else "")
                        + "."
                    ),
                }

            # Attendance: absent/present/leave detection
            if table == "attendance_logs":
                for status_word, status_val in [
                    ("absent", "Absent"), ("present", "Present"), ("leave", "Leave"), ("late", "Late")
                ]:
                    if status_word in ui_lower:
                        return {
                            "intent": "read_db",
                            "target_table": "attendance_logs",
                            "search_term": status_val,
                            "empty_response": (
                                f"No employees marked as {status_val} "
                                f"{'today' if date_term == 'today' else 'for that period'}."
                            ),
                        }
                return {
                    "intent": "read_db",
                    "target_table": "attendance_logs",
                    "search_term": date_term or "today",
                    "empty_response": "No attendance records found for that period.",
                }

            # HR employees: named entity aware
            if table == "hr_employees":
                if re.search(r"\b(absent|on\s+leave|leave\s+today)\b", ui, re.IGNORECASE):
                    return {
                        "intent": "read_db",
                        "target_table": "attendance_logs",
                        "search_term": "Absent",
                        "empty_response": "No employees are absent today — everyone is present.",
                    }
                term = named_entity or (date_term if date_term else "all")
                return {
                    "intent": "read_db",
                    "target_table": "hr_employees",
                    "search_term": term,
                    "empty_response": "No employees found matching that query.",
                }

            # Sale records: date + item + customer aware, friendly intro
            if table == "sale_records":
                _sale_filters: dict = {}
                if date_term:
                    _sale_filters["date_range"] = date_term
                # Item name filter (e.g. "show sales of belt")
                if named_entity:
                    _sale_filters["item_name"] = named_entity
                # Customer filter (e.g. "show sales to Ahmed") — skip month names.
                _cust_m = re.search(
                    r"\b(?:to|for|by|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", ui
                )
                if _cust_m and not named_entity and _cust_m.group(1).lower() not in _MONTH_NAME_MAP:
                    _sale_filters["customer_name"] = _cust_m.group(1)

                _friendly = (
                    f"Here are your sales records {_period_label}."
                    if not named_entity
                    else f"Here are sales of **{named_entity}** {_period_label}."
                )

                if _sale_filters:
                    return {
                        "intent": "read_db",
                        "target_table": "sale_records",
                        "search_term": date_term or "all",
                        "payload": {
                            "action": "SELECT",
                            "target_table": "sale_records",
                            "filters": _sale_filters,
                            "friendly_intro": _friendly,
                            "show_count": want_count,
                        },
                        "empty_response": (
                            f"No sales found {_period_label}"
                            + (f" for {named_entity}" if named_entity else "")
                            + ". Record a sale by saying 'sell 2 belt at 40'."
                        ),
                    }
                return {
                    "intent": "read_db",
                    "target_table": "sale_records",
                    "search_term": "all",
                    "empty_response": "No sales recorded yet. Start by saying 'sell 2 belt at 40'.",
                }

            # Finance entries: expense / revenue / profit-loss aware
            if table == "finance_entries":
                _fin_filters: dict = {}
                if date_term:
                    _fin_filters["date_range"] = date_term

                _is_expense = bool(re.search(
                    r"\b(expense|expenses|cost|costs|spending|expenditure)\b", ui, re.IGNORECASE))
                _is_revenue = bool(re.search(
                    r"\b(revenue|income|earning|earnings|sales\s+revenue|receipt)\b", ui, re.IGNORECASE))
                _is_profit = bool(re.search(
                    r"\b(profit|net\s+income|net\s+profit|surplus)\b", ui, re.IGNORECASE))
                _is_loss = bool(re.search(
                    r"\b(loss|losses|deficit|net\s+loss)\b", ui, re.IGNORECASE))

                # Profit or Loss → COMPUTED_AGGREGATE (revenue − expenses)
                if _is_profit or _is_loss:
                    return {
                        "intent": "read_db",
                        "target_table": "finance_entries",
                        "search_term": date_term or "all",
                        "payload": {
                            "action": "COMPUTED_AGGREGATE",
                            "target_table": "finance_entries",
                            "filters": _fin_filters,
                            "special_action": "profit_loss",
                            "friendly_intro": (
                                f"Here is your {'profit' if _is_profit else 'loss'} "
                                f"summary {_period_label}."
                            ),
                        },
                        "empty_response": f"No finance data found {_period_label}.",
                    }

                # Expense filter
                if _is_expense:
                    _fin_filters["entry_type"] = "EXPENSE"
                    return {
                        "intent": "read_db",
                        "target_table": "finance_entries",
                        "search_term": date_term or "all",
                        "payload": {
                            "action": "SELECT",
                            "target_table": "finance_entries",
                            "filters": _fin_filters,
                            "friendly_intro": f"Here are your expenses {_period_label}.",
                            "show_count": want_count,
                        },
                        "empty_response": (
                            f"No expenses recorded {_period_label}. "
                            "Add one by saying 'add expense of 5000 for rent'."
                        ),
                    }

                # Revenue filter
                if _is_revenue:
                    _fin_filters["entry_type"] = "REVENUE"
                    return {
                        "intent": "read_db",
                        "target_table": "finance_entries",
                        "search_term": date_term or "all",
                        "payload": {
                            "action": "SELECT",
                            "target_table": "finance_entries",
                            "filters": _fin_filters,
                            "friendly_intro": f"Here is your revenue {_period_label}.",
                            "show_count": want_count,
                        },
                        "empty_response": f"No revenue entries recorded {_period_label}.",
                    }

                # All finance entries with a date filter
                if _fin_filters:
                    return {
                        "intent": "read_db",
                        "target_table": "finance_entries",
                        "search_term": date_term or "all",
                        "payload": {
                            "action": "SELECT",
                            "target_table": "finance_entries",
                            "filters": _fin_filters,
                            "friendly_intro": f"Here are all finance entries {_period_label}.",
                            "show_count": want_count,
                        },
                        "empty_response": f"No finance entries found {_period_label}.",
                    }
                return {
                    "intent": "read_db",
                    "target_table": "finance_entries",
                    "search_term": "all",
                    "empty_response": (
                        "No finance entries yet. "
                        "They are created automatically on sales and PO receipts."
                    ),
                }

            # Leave requests: status detection
            if table == "leave_requests":
                for status_word, status_val in [
                    ("pending", "Pending"), ("approved", "Approved"), ("rejected", "Rejected")
                ]:
                    if status_word in ui_lower:
                        return {
                            "intent": "read_db",
                            "target_table": "leave_requests",
                            "search_term": status_val,
                            "empty_response": f"No {status_val.lower()} leave requests found.",
                        }
                return {
                    "intent": "read_db",
                    "target_table": "leave_requests",
                    "search_term": named_entity or "all",
                    "empty_response": "No leave requests found matching that criteria.",
                }

            # Customers
            if table == "customers":
                return {
                    "intent": "read_db",
                    "target_table": "customers",
                    "search_term": named_entity or "all",
                    "empty_response": (
                        "No customers found. "
                        "Customers are created automatically when you process a sale."
                    ),
                }

            # Generic fallback for any other table
            return {
                "intent": "read_db",
                "target_table": table,
                "search_term": named_entity or (date_term if date_term else "all"),
            }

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


def _build_pre_llm_response(user_input: str) -> dict | None:
    """
    Intercepts deterministic read queries BEFORE the LLM call.
    Returns a complete response dict, or None to let the LLM handle it.

    Covers: how-many/count, sales by period, profit/loss, expense/revenue/finance
    by period, purchase-order status, and low-stock queries. Emits the same
    payload shapes execute_advanced_query already understands.
    """
    ui = user_input.strip()
    ul = ui.lower()

    # ── Month name detection ──────────────────────────────────────────
    _MMAP = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
    }
    _MRE = re.compile(
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\b(?:\s+(\d{4}))?",
        re.IGNORECASE,
    )
    _mn = _MRE.search(ui)
    named_month = _MMAP.get(_mn.group(1).lower()) if _mn else None
    named_year = (int(_mn.group(2)) if _mn and _mn.group(2) else local_now().year)

    # ── Date term ─────────────────────────────────────────────────────
    dt = None
    if "today" in ul:                                 dt = "today"
    elif "yesterday" in ul:                           dt = "yesterday"
    elif "this week" in ul or "current week" in ul:   dt = "this_week"
    elif "last week" in ul:                           dt = "last_week"
    elif "this month" in ul or "current month" in ul: dt = "this_month"
    elif "last month" in ul or "previous month" in ul: dt = "last_month"
    elif "this year" in ul or "current year" in ul:   dt = "this_year"
    elif named_month:
        dt = f"month_{named_month}_{named_year}"

    # "till now" / "so far" → all records, no date filter
    _till = bool(re.search(
        r"\b(till\s+now|so\s+far|to\s+date|all\s+time|"
        r"till\s+today|up\s+to\s+now|till\s+date)\b", ul
    ))
    if _till:
        dt = None

    # Period label for messages
    _pl = (
        f"for {_mn.group(1).title()} {named_year}" if (named_month and _mn)
        else f"for {dt.replace('_', ' ')}" if dt
        else "— all time"
    )

    # ── Helper: finance SELECT payload ────────────────────────────────
    def _fin_select(entry_type=None, intro=""):
        f: dict = {}
        if dt: f["date_range"] = dt
        if entry_type: f["entry_type"] = entry_type
        return {
            "intent": "read_db",
            "target_table": "finance_entries",
            "search_term": dt or "all",
            "payload": {
                "action": "SELECT",
                "target_table": "finance_entries",
                "filters": f,
                "friendly_intro": intro,
            },
            "empty_response": f"No {entry_type.lower() + ' ' if entry_type else ''}entries found {_pl}.",
        }

    # ── Helper: profit/loss payload ───────────────────────────────────
    def _pnl(intro=""):
        f: dict = {}
        if dt: f["date_range"] = dt
        return {
            "intent": "read_db",
            "target_table": "finance_entries",
            "search_term": dt or "all",
            "payload": {
                "action": "COMPUTED_AGGREGATE",
                "target_table": "finance_entries",
                "filters": f,
                "special_action": "profit_loss",
                "friendly_intro": intro,
            },
            "empty_response": f"No finance data found {_pl}.",
        }

    # ════════════════════════════════════════════════════════════════
    # BLOCK 1 — HOW MANY / COUNT queries
    # ════════════════════════════════════════════════════════════════
    _COUNT_Q = re.compile(
        r"\b(how many|count|total number|number of|"
        r"how much stock|how many are there)\b",
        re.IGNORECASE,
    )
    if _COUNT_Q.search(ui):
        _ctbl_map = [
            (r"\b(vendor|vendors|supplier|suppliers)\b",           "vendors"),
            (r"\b(customer|customers|client|clients|buyer)\b",     "customers"),
            (r"\b(employee|employees|staff|worker|workers)\b",     "hr_employees"),
            (r"\b(raw\s+material|raw\s+materials|material)\b",     "raw_materials"),
            (r"\b(production|batch|batches|manufacturing)\b",      "production_batches"),
            (r"\b(purchase\s+order|purchase\s+orders|po|pos)\b",   "purchase_orders"),
            (r"\b(product|products|item|items|inventory|stock)\b", "inventory_items"),
            (r"\b(sale|sales|transaction|transactions|sold)\b",    "sale_records"),
            (r"\b(finance|expense|expenses|revenue|entry)\b",      "finance_entries"),
            (r"\b(leave|leaves|leave\s+request)\b",                "leave_requests"),
            (r"\b(attendance)\b",                                  "attendance_logs"),
        ]
        # Status for production_batches
        _bs = None
        if re.search(r"\bfinished\b|\bcompleted\b|\bdone\b", ul):  _bs = "FINISHED"
        elif re.search(r"\bpending\b|\bnot\s+started\b", ul):      _bs = "PENDING"
        elif re.search(r"\bassembl\b|\bin\s+progress\b", ul):      _bs = "ASSEMBLING"
        elif re.search(r"\bqc\b|\bquality\b", ul):                 _bs = "QC"
        # Status for purchase_orders
        _ps = None
        if re.search(r"\breceived\b", ul):       _ps = "RECEIVED"
        elif re.search(r"\bsent\b", ul):         _ps = "SENT"
        elif re.search(r"\bcancell\b", ul):      _ps = "CANCELLED"
        elif re.search(r"\bdraft\b", ul):        _ps = "DRAFT"
        # Stock condition
        _low = bool(re.search(
            r"\b(low\s+stock|below\s+reorder|running\s+low|"
            r"low\s+quantity|out\s+of\s+stock)\b", ul))
        _exp = bool(re.search(r"\b(expir|expired|expiring)\b", ul))

        for pat, tbl in _ctbl_map:
            if re.search(pat, ui, re.IGNORECASE):
                _f: dict = {}
                if dt: _f["date_range"] = dt
                if tbl == "production_batches" and _bs:
                    _f["status"] = _bs
                    if _bs == "FINISHED" and dt:
                        _f["date_col_override"] = "finished_at"
                if tbl == "purchase_orders" and _ps:
                    _f["status"] = _ps
                _sp = ""
                if tbl in ("inventory_items", "raw_materials"):
                    if _low:
                        _sp = "below_reorder_level"
                    elif _exp:
                        _sp = "expiring_soon"
                return {
                    "intent": "read_db",
                    "target_table": tbl,
                    "search_term": "all",
                    "payload": {
                        "action": "SELECT",
                        "target_table": tbl,
                        "filters": _f,
                        "special_filter": _sp,
                        "show_count": True,
                        "friendly_intro": (
                            f"Here are your {tbl.replace('_', ' ')} records"
                            + (f" — {_bs or _ps}" if (_bs or _ps) else "")
                            + (f" {_pl}" if (dt or _till) else "")
                            + "."
                        ),
                    },
                    "empty_response": (
                        f"No {tbl.replace('_', ' ')} records found"
                        + (f" with status {_bs or _ps}" if (_bs or _ps) else "")
                        + (f" {_pl}" if dt else "") + "."
                    ),
                }

    # ════════════════════════════════════════════════════════════════
    # BLOCK 2 — SALES by date / month
    # ════════════════════════════════════════════════════════════════
    _SALE_RE = re.compile(r"\b(sale|sales|transaction|transactions|sold)\b", re.IGNORECASE)
    _SALE_SHOW = re.compile(
        r"\b(show|display|list|give|get|fetch|view|see|"
        r"check|tell\s+me|what|report)\b",
        re.IGNORECASE,
    )
    if _SALE_RE.search(ui) and (dt or _till) and _SALE_SHOW.search(ui):
        _f = {}
        if dt: _f["date_range"] = dt
        return {
            "intent": "read_db",
            "target_table": "sale_records",
            "search_term": dt or "all",
            "payload": {
                "action": "SELECT",
                "target_table": "sale_records",
                "filters": _f,
                "friendly_intro": f"Here are your sales records {_pl}.",
            },
            "empty_response": (
                f"No sales recorded {_pl}. "
                "Record a sale by saying 'sell 2 belt at 40'."
            ),
        }

    # ════════════════════════════════════════════════════════════════
    # BLOCK 3 — PROFIT / LOSS
    # ════════════════════════════════════════════════════════════════
    _PNL_RE = re.compile(
        r"\b(profit|loss|net\s+income|net\s+profit|"
        r"net\s+loss|surplus|deficit)\b",
        re.IGNORECASE,
    )
    if _PNL_RE.search(ui):
        _is_p = bool(re.search(r"\b(profit|surplus|net\s+income)\b", ul))
        return _pnl(
            f"Here is your {'profit' if _is_p else 'loss/profit'} summary {_pl}."
        )

    # ════════════════════════════════════════════════════════════════
    # BLOCK 4 — EXPENSE / REVENUE / FINANCE by date
    # ════════════════════════════════════════════════════════════════
    _FIN_RE = re.compile(
        r"\b(expense|expenses|revenue|income|finance|financial|"
        r"earning|earnings|ledger|entry|entries|spending)\b",
        re.IGNORECASE,
    )
    if _FIN_RE.search(ui) and (dt or _till or named_month):
        _is_exp = bool(re.search(r"\b(expense|expenses|cost|costs|spending)\b", ul))
        _is_rev = bool(re.search(r"\b(revenue|income|earning|earnings)\b", ul))
        if _is_exp:
            return _fin_select("EXPENSE", f"Here are your expenses {_pl}.")
        elif _is_rev:
            return _fin_select("REVENUE", f"Here is your revenue {_pl}.")
        else:
            return _fin_select(None, f"Here are all finance entries {_pl}.")

    # ════════════════════════════════════════════════════════════════
    # BLOCK 5 — PURCHASE ORDER status
    # ════════════════════════════════════════════════════════════════
    _PO_RE = re.compile(r"\b(purchase\s+order|purchase\s+orders|po|pos)\b", re.IGNORECASE)
    if _PO_RE.search(ui):
        _po_f: dict = {}
        if dt: _po_f["date_range"] = dt
        _ps = None
        if re.search(r"\b(received|delivered|completed)\b", ul):  _ps = "RECEIVED"
        elif re.search(r"\b(sent|dispatched|issued)\b", ul):      _ps = "SENT"
        elif re.search(r"\b(cancelled|canceled)\b", ul):          _ps = "CANCELLED"
        elif re.search(r"\b(draft|not\s+sent)\b", ul):            _ps = "DRAFT"
        elif re.search(r"\b(not\s+received|outstanding)\b", ul):  _ps = None
        if _ps: _po_f["status"] = _ps
        _sl = _ps or "all"
        return {
            "intent": "read_db",
            "target_table": "purchase_orders",
            "search_term": _sl,
            "payload": {
                "action": "SELECT",
                "target_table": "purchase_orders",
                "filters": _po_f,
                "show_count": True,
                "friendly_intro": (
                    f"Here are your **{_sl}** purchase orders"
                    + (f" {_pl}" if dt else "") + "."
                ),
            },
            "empty_response": (
                f"No {_sl.lower()} purchase orders found"
                + (f" {_pl}" if dt else "") + "."
            ),
        }

    # ════════════════════════════════════════════════════════════════
    # BLOCK 6 — LOW STOCK
    # ════════════════════════════════════════════════════════════════
    _LOW_RE = re.compile(
        r"\b(low\s+stock|below\s+reorder|running\s+low|"
        r"low\s+quantity|out\s+of\s+stock|need\s+reorder|"
        r"low\s+inventory|low\s+in\s+stock)\b",
        re.IGNORECASE,
    )
    if _LOW_RE.search(ui):
        _tbl = "raw_materials" if re.search(
            r"\b(raw\s+material|raw\s+materials|material)\b", ul
        ) else "inventory_items"
        return {
            "intent": "read_db",
            "target_table": _tbl,
            "search_term": "all",
            "payload": {
                "action": "SELECT",
                "target_table": _tbl,
                "filters": {},
                "special_filter": "below_reorder_level",
                "friendly_intro": (
                    f"Here are the low-stock items in "
                    f"{'raw materials' if _tbl == 'raw_materials' else 'inventory'}."
                ),
            },
            "empty_response": "All items are above their reorder levels.",
        }

    return None   # no intercept — let the LLM handle it


def _heuristic_schema_protection(user_input: str) -> dict | None:
    """Block dangerous schema-level operations and return a helpful message.

    Returns a chat intent with a blocking response if the query is destructive,
    or None if the query is safe.
    """
    ui = user_input.strip()

    # Pattern 1: explicit danger verbs + a schema target OR a concrete table name.
    # The table-name arm catches "truncate inventory" / "wipe sales" where the user
    # names the table directly instead of saying the literal word "table".
    if _SCHEMA_DANGER_RE.search(ui) and (_SCHEMA_TARGET_RE.search(ui) or _detect_table(ui)):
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
    "raw_materials":   ("add_inventory", "item_name"),
    "vendors":         ("add_customer",  "full_name"),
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

    # ── UPDATE / CHANGE / EDIT ────────────────────────────────────────────
    _UPDATE_RE = re.compile(
        r"\b(update|change|edit|modify|set|rename)\b",
        re.IGNORECASE,
    )
    if _UPDATE_RE.search(ui):
        # Detect: "update Fahad salary to 25000"
        _SALARY_RE = re.compile(
            r"\b(?:update|change|set)\s+(\w[\w\s]+?)\s*(?:\'s)?\s+"
            r"(?:salary|pay|wage)\s+to\s+([\d,]+)",
            re.IGNORECASE,
        )
        m_sal = _SALARY_RE.search(ui)
        if m_sal:
            name = m_sal.group(1).strip()
            amount = float(m_sal.group(2).replace(",", ""))
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "UPDATE",
                    "target_table": "hr_employees",
                    "conditions": {"full_name": name},
                    "new_data": {"salary": amount},
                },
            }

        # Detect: "update stock of Samsung Phone to 50"
        _STOCK_RE = re.compile(
            r"\b(?:update|change|set)\s+(?:stock|quantity|qty)\s+(?:of\s+)?(.+?)\s+to\s+(\d+)",
            re.IGNORECASE,
        )
        m_stk = _STOCK_RE.search(ui)
        if m_stk:
            item = m_stk.group(1).strip()
            qty = int(m_stk.group(2))
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "UPDATE",
                    "target_table": "inventory_items",
                    "conditions": {"item_name": item},
                    "new_data": {"quantity": qty},
                },
            }

        # Detect: "update price of Belt to 45"
        _PRICE_RE = re.compile(
            r"\b(?:update|change|set)\s+(?:price|cost|unit_cost)\s+(?:of\s+)?(.+?)\s+to\s+([\d.]+)",
            re.IGNORECASE,
        )
        m_price = _PRICE_RE.search(ui)
        if m_price:
            item = m_price.group(1).strip()
            price = float(m_price.group(2))
            t = _detect_table(ui) or "inventory_items"
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "UPDATE",
                    "target_table": t,
                    "conditions": {"item_name": item},
                    "new_data": {"unit_cost": price},
                },
            }

        # Detect: "update status of batch 5 to FINISHED"
        _BATCH_STATUS_RE = re.compile(
            r"\b(?:update|change|set|advance|move)\s+(?:status\s+of\s+)?batch\s+"
            r"(?:number\s+|#\s*)?(\d+)\s+to\s+(PENDING|ASSEMBLING|QC|FINISHED)",
            re.IGNORECASE,
        )
        m_bs = _BATCH_STATUS_RE.search(ui)
        if m_bs:
            return {
                "intent": "chat",
                "response": (
                    f"Batch status updates are done on the Production page. "
                    f"Go to Production → Batches → find batch #{m_bs.group(1)} "
                    f"→ click Advance Status to move it to {m_bs.group(2).upper()}."
                ),
            }

    # ── ADD / INSERT / CREATE ────────────────────────────────────────────
    if re.search(r"\b(add|insert|create)\b", ui_lower):
        # ── RAW MATERIAL EXPLICIT ADD ─────────────────────────────────────
        # "add Steel Pipe as raw material" / "add Battery to raw materials"
        _RAW_ADD_RE = re.compile(
            r"\b(?:add|insert|create)\s+(.+?)\s+(?:as\s+(?:a\s+)?raw\s+material|"
            r"to\s+raw\s+(?:material|materials|inventory))\b",
            re.IGNORECASE,
        )
        m_raw = _RAW_ADD_RE.search(ui)
        if m_raw:
            item_name = m_raw.group(1).strip().rstrip(".,!?")
            # Try to extract quantity if present ("add 20 Steel Pipe as raw material")
            qty_m = re.search(r"(\d+)\s+(?:units?\s+(?:of\s+)?)?", item_name)
            qty = int(qty_m.group(1)) if qty_m else None
            if qty:
                item_name = re.sub(r"^\d+\s+(?:units?\s+(?:of\s+)?)?", "", item_name).strip()
            return {
                "intent": "modify_db",
                "payload": {
                    "action": "INSERT",
                    "target_table": "raw_materials",
                    "data": {
                        "item_name": item_name,
                        "sku": None,
                        "quantity": qty,
                        "unit_cost": None,
                        "reorder_level": None,
                        "supplier": None,
                        "lead_time_days": None,
                        "material_grade": None,
                    },
                },
            }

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
    r"\b(?:create\s+(?:a\s+)?production\s+(?:order|batch)\s+for|produce|manufacture|build|assemble)\s+"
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
    "I'm here to help you manage SmartBiz AI. You can ask me anything:\n\n"
    "**View your data:**\n"
    "  • \"Show today's sales\"\n"
    "  • \"How much milk is in stock?\"\n"
    "  • \"Show all employees\"\n"
    "  • \"P&L for this month\"\n\n"
    "**Make changes:**\n"
    "  • \"Add 50 kg of cotton to raw materials\"\n"
    "  • \"Sell 3 Samsung Phone to Ahmed\"\n"
    "  • \"Update Fahad's salary to 25000\"\n"
    "  • \"Mark Ahmed as present today\"\n\n"
    "**Production & Supply Chain:**\n"
    "  • \"Assign Yazdan to produce 200 chairs by Friday\"\n"
    "  • \"Show all purchase orders\"\n"
    "  • \"Which batches are overdue?\"\n\n"
    "**Reports & Insights:**\n"
    "  • \"Run payroll for this month\"\n"
    "  • \"Show low stock items\"\n"
    "  • \"Which product sells the most?\"\n\n"
    "You can also ask me anything about the system, business concepts, "
    "or how SmartBiz AI works. I understand both English and Urdu!"
)


# Matches a message that opens like a question — used only to give a friendlier
# "I'm offline" reply when the LLM is down and no ERP heuristic could route it.
_OFFLINE_QUESTION_RE = re.compile(
    r"^\s*(what|how|why|who|when|where|is|are|can|does|do|which|tell\s+me|explain|define)\b",
    re.IGNORECASE,
)


def _runtime_json_builder(user_input: str) -> dict | None:
    """
    Last-resort intelligent JSON builder for prompts that match no heuristic
    pattern and no LLM is available. Uses layered keyword matching to infer the
    most likely intent and constructs a valid JSON response at runtime.

    Returns None only if absolutely no intent can be determined.
    """
    ui = user_input.strip()
    ui_lower = ui.lower()

    # ── Extract numbers ───────────────────────────────────────────────
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", ui)
    first_num = float(numbers[0]) if numbers else None
    first_int = int(float(numbers[0])) if numbers else None

    # ── Extract candidate entity names ─────────────────────────────────
    # Capitalised words (Samsung, Fahad) plus whatever follows of/for/named/called.
    proper_nouns = re.findall(r"\b[A-Z][a-z]+\b", ui)
    after_prep = re.findall(
        r"(?:of|for|named?|called)\s+([A-Za-z][\w\s]+?)(?:\s+(?:to|from|in|at|on|with)|\s*$)",
        ui, re.IGNORECASE
    )
    entity_names = proper_nouns + [p.strip() for p in after_prep]

    # ── Detect date context ───────────────────────────────────────────
    date_term = None
    if "today" in ui_lower: date_term = "today"
    elif "this week" in ui_lower: date_term = "this_week"
    elif "this month" in ui_lower or "current month" in ui_lower: date_term = "current_month"
    elif "last month" in ui_lower: date_term = "last_month"
    elif "this year" in ui_lower: date_term = "this_year"

    # ── Detect target table ───────────────────────────────────────────
    table = _detect_table(ui) or _guess_table_from_keywords(ui)

    # ── COUNT / "how many" → aggregate read (safety net) ───────────────
    # Mirrors the COUNT route in _heuristic_read_route so an unknown-prompt
    # count still returns a number instead of dead-ending.
    if re.search(r"\b(how many|count|total number|number of)\b", ui, re.IGNORECASE):
        if table:
            return {
                "intent": "read_db",
                "target_table": table,
                "search_term": "all",
                "payload": {
                    "action": "AGGREGATE",
                    "target_table": table,
                    "aggregate_fn": "COUNT",
                    "aggregate_col": "*",
                },
                "empty_response": f"No {table.replace('_', ' ')} found yet.",
            }

    # ── Detect intent ─────────────────────────────────────────────────
    is_read   = bool(_READ_RE.search(ui))
    is_modify = bool(_MODIFY_RE.search(ui))
    is_question = bool(re.search(
        r"\b(what|how|when|where|who|which|why|is|are|was|were|can|could|should|would|do|does|did)\b",
        ui, re.IGNORECASE
    ))

    # Greeting / small talk
    if re.search(r"\b(hello|hi|hey|good\s*(morning|evening|afternoon)|thanks|thank\s+you|bye)\b", ui, re.IGNORECASE):
        return {
            "intent": "chat",
            "response": (
                "Hello! I'm SmartBiz AI, your ERP assistant. "
                "I can help you manage inventory, sales, HR, production, "
                "finance, and supply chain. What would you like to do?"
            ),
        }

    # General help / what can you do
    if re.search(r"\b(help|what can you do|capabilities|features|how to use|guide)\b", ui, re.IGNORECASE):
        return {
            "intent": "chat",
            "response": (
                "I can help with:\n"
                "📦 **Inventory** — add, update, view, low-stock alerts\n"
                "💰 **Sales** — record sales, view revenue, profit tracking\n"
                "👥 **HR** — employees, attendance, leave, payroll\n"
                "🏭 **Production** — batches, BOM, cost config\n"
                "🚚 **Supply Chain** — vendors, purchase orders\n"
                "📊 **Finance** — entries, P&L reports\n"
                "🤖 **AI** — ask anything in plain English!"
            ),
        }

    # WRITE intent — table detected — open form (safest fallback for writes)
    if is_modify and table:
        form_info = _TABLE_FORM_MAP.get(table)
        if form_info:
            form_name, name_field = form_info
            prefilled = {}
            if entity_names:
                prefilled[name_field] = entity_names[0]
            if first_num and "quantity" in ui_lower:
                prefilled["quantity"] = first_int
            return {
                "intent": "open_form",
                "form": form_name,
                "prefilled_data": prefilled,
                "message": (
                    "I couldn't fully parse your request. "
                    "Opening the form — please fill in the details."
                ),
                "_runtime_built": True,
            }

    # Numbers present but no table — likely an inventory/sale query
    if first_num and not table:
        if re.search(r"\b(sell|sold|sale)\b", ui, re.IGNORECASE):
            return {
                "intent": "open_form",
                "form": "add_sale",
                "prefilled_data": {"quantity_sold": first_int},
                "message": "Opening sale form. Please complete the item name and price.",
            }
        if re.search(r"\b(add|insert)\b", ui, re.IGNORECASE):
            return {
                "intent": "open_form",
                "form": "add_inventory",
                "prefilled_data": {"quantity": first_int},
                "message": "Opening inventory form. Please complete the item name and cost.",
            }

    # READ intent (or a bare question) — return a read_db best guess. When no table
    # can be inferred we default to inventory_items rather than dead-ending, so a
    # vague read like "show me the belt" still produces a valid read_db response.
    if (is_read or is_question) and not is_modify:
        tbl = table or "inventory_items"
        search = date_term or (entity_names[0] if entity_names else "all")
        return {
            "intent": "read_db",
            "target_table": tbl,
            "search_term": search,
            "empty_response": f"No {tbl.replace('_', ' ')} records found.",
            "_runtime_built": True,
        }

    # Absolute fallback — a detected table with no clear verb → read it.
    if table:
        return {
            "intent": "read_db",
            "target_table": table,
            "search_term": "all",
            "empty_response": f"No {table.replace('_', ' ')} records found.",
            "_runtime_built": True,
        }

    return None   # Cannot determine intent


def _heuristic_fallback_chain(user_input: str) -> dict:
    """Single source of truth for LLM-free routing.

    Used whenever the LLM is unavailable (circuit breaker open, API timeout, or
    any exception). Mirrors the original except-block priority order:
      casual → schema protection → production → read → modify → helpful fallback.
    """
    # Priority 0: Greetings / casual messages work without the LLM
    casual = _handle_casual_message(user_input)
    if casual:
        return casual

    # Priority 1: Block dangerous schema operations even without the LLM
    schema_block = _heuristic_schema_protection(user_input)
    if schema_block:
        logger.info("chat_engine: heuristic schema protection blocked: %s", user_input[:80])
        return schema_block

    # Priority 2: Route production orders even without the LLM
    prod = _heuristic_production_route(user_input)
    if prod:
        logger.info("chat_engine: production heuristic fallback succeeded")
        return prod

    # Priority 3: Route obvious read queries even without the LLM
    heuristic = _heuristic_read_route(user_input)
    if heuristic:
        logger.info("chat_engine: heuristic read_db fallback succeeded — %s", heuristic)
        return heuristic

    # Priority 4: Route modify/add/delete/sell queries without the LLM
    modify = _heuristic_modify_route(user_input)
    if modify:
        logger.info("chat_engine: heuristic modify fallback succeeded — %s", modify.get("intent"))
        return modify

    # Priority 5: A clearly-phrased question that no heuristic could route is almost
    # certainly general knowledge the (now-unavailable) LLM would have answered.
    # Return an honest "offline" reply rather than the generic ERP examples fallback.
    if _OFFLINE_QUESTION_RE.match(user_input.strip()):
        return {
            "intent": "chat",
            "response": (
                "That's a great question! I'm running in offline mode right now "
                "(the AI service is temporarily unavailable), so I can only handle "
                "basic ERP operations at the moment. Please try again shortly — or "
                "ask me to show/add/update your data and I'll handle it with my "
                "built-in routing."
            ),
        }

    # Priority 6: Last-resort runtime JSON builder — infer a best-guess intent
    # for prompts no heuristic matched, before falling back to the generic help.
    runtime = _runtime_json_builder(user_input)
    if runtime:
        logger.info("chat_engine: runtime JSON builder produced result: intent=%s",
                    runtime.get("intent"))
        return runtime

    # Priority 7: Helpful fallback with example operations
    return {"intent": "chat", "response": _FALLBACK_RESPONSE}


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
    r"what\s+are\s+you\s+capable\s+of|your\s+capabilities|"
    r"what\s+modules|list\s+(?:all\s+)?(?:your\s+)?(?:features|modules|capabilities)|"
    r"what\s+is\s+smartbiz)\b",
    re.IGNORECASE,
)
# Thanks / appreciation.
_THANKS_RE = re.compile(
    r"\b(thank(s| you)?|thx|jazak|shukria|great|awesome|perfect|well\s+done)\b",
    re.IGNORECASE,
)
# Who built this / about the team.
_TEAM_RE = re.compile(
    r"\b(who\s+(built|made|created|developed)|about\s+the\s+(team|developers?)|"
    r"who\s+are\s+you|tell\s+me\s+about\s+(yourself|this\s+system|smartbiz))\b",
    re.IGNORECASE,
)
_TEAM_TEXT = (
    "SmartBiz AI was built as a Final Year Project at COMSATS University Islamabad, "
    "Abbottabad Campus by:\n\n"
    "**Fahad Hassan** (FA22-BCS-078) — AI/ML Engineer\n"
    "**Awais Khan** (FA22-BCS-048) — Frontend Developer\n"
    "**Yazdan Ali** (FA22-BCS-042) — Database Engineer\n\n"
    "Supervised by **Miss Gul-e-Laraib**.\n\n"
    "The system is an AI-powered ERP for Pakistani SMEs, featuring 15 modules, a "
    "Llama 3.3-70B (Groq) natural-language interface, EasyOCR receipt scanning, "
    "4-role RBAC, an immutable audit trail, and production + supply-chain automation."
)

# Urdu / Roman-Urdu greetings — Pakistani users often open in Urdu.
_URDU_GREETING_RE = re.compile(
    r"\b(aoa|assalamualaikum|walaikum\s+assalam|salaam|salam|ji|haan|"
    r"kya\s+haal|theek\s+ho|kaise\s+ho)\b",
    re.IGNORECASE,
)
# Roman-Urdu "what can you do" / help.
_URDU_HELP_RE = re.compile(
    r"\b(kya\s+kar\s+sakta|kya\s+kar\s+sakte|mujhe\s+batao|"
    r"help\s+karo|kya\s+karta\s+hai|modules\s+kya\s+hain)\b",
    re.IGNORECASE,
)


def _handle_casual_message(user_input: str) -> dict | None:
    """Return a friendly chat response for greetings and casual messages.

    Returns None when the message is not casual so normal routing continues.
    """
    ui = user_input.strip()

    # Urdu greetings / help first — Urdu tokens (salaam, aoa, …) also appear in the
    # English greeting regex, so check the bilingual responses before it. Real
    # commands ("salam, aaj ki sale dikhao") still fall through to routing.
    if _URDU_GREETING_RE.search(ui) and not _READ_RE.search(ui) and not _MODIFY_RE.search(ui):
        return {
            "intent": "chat",
            "response": (
                "Walaikum Assalam! \U0001f60a Main SmartBiz AI hoon — aapka intelligent "
                "business assistant. Aap mujhse kuch bhi pooch sakte hain — "
                "inventory, sales, finance, HR, ya kuch bhi.\n\n"
                "Hello! I'm SmartBiz AI, your business assistant. "
                "Feel free to ask me anything in English or Urdu!"
            ),
        }

    if _URDU_HELP_RE.search(ui) and not _READ_RE.search(ui) and not _MODIFY_RE.search(ui):
        return {
            "intent": "chat",
            "response": (
                "Main SmartBiz AI hoon — aapke business ke liye ek complete "
                "ERP system. Main yeh sab kar sakta hoon:\n\n"
                "\U0001f4e6 **Inventory & Raw Materials** — stock check, add, update\n"
                "\U0001f4b0 **Sales** — sale record karna, invoices, customer history\n"
                "\U0001f4b5 **Finance** — revenue, expenses, P&L reports\n"
                "\U0001f465 **HR & Payroll** — employees, attendance, salary, payroll\n"
                "\U0001f3ed **Production** — BOM, batches, FINISHED automation\n"
                "\U0001f69a **Supply Chain** — vendors, purchase orders, auto-reorder\n"
                "\U0001f4ca **Executive Dashboard** — KPIs aur AI summary\n\n"
                "Bas bolein — main samjhunga! \U0001f91d"
            ),
        }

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

    # Thanks — but only when the message is purely appreciation. Words like "great"
    # are common, so if the message ALSO carries a read/modify command, let it route.
    if _THANKS_RE.search(ui) and not _READ_RE.search(ui) and not _MODIFY_RE.search(ui):
        return {
            "intent": "chat",
            "response": (
                "You're welcome! \U0001f60a I'm always here to help you manage your "
                "business. Is there anything else you need?"
            ),
        }

    # Who built this / about the team.
    if _TEAM_RE.search(ui):
        return {"intent": "chat", "response": _TEAM_TEXT}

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
You are SmartBiz AI — the intelligent brain of a complete ERP system for
Pakistani small and medium businesses. You are NOT a narrow chatbot.
You are a smart business assistant who routes ERP operations, answers any
question about the business or system, and understands natural language
(including informal phrasing, typos, and Urdu-English mixing).

Built as a FYP by Fahad Hassan (FA22-BCS-078, AI/ML), Awais Khan
(FA22-BCS-048, Frontend), Yazdan Ali (FA22-BCS-042, Database); supervised
by Miss Gul-e-Laraib — COMSATS University Islamabad, Abbottabad Campus.
15 MODULES: Inventory (FIFO+batch/expiry), Raw Materials, Sales (FIFO+invoice
PDF), Finance (REVENUE/EXPENSE+P&L), HR, Attendance, Leave, Payroll,
Production (BOM+FINISHED auto), Supply Chain (vendors/POs/auto-reorder),
Customers, Executive Dashboard, Audit Log, AI Feedback, Receipt Scanner.
TECH: FastAPI/Python 3.12, PostgreSQL+SQLModel, React 19/Vite, Llama 3.3-70B
via Groq (you), EasyOCR+LayoutLMv3 (OCR), pgvector, APScheduler, JWT+bcrypt.
PRINCIPLES: you never write DB directly (HITL in UI confirms); Python does all
arithmetic; circuit breaker falls back to heuristics if Groq is down; every
write is audit-logged with before/after state.

=====================================
OUTPUT CONTRACT — NO EXCEPTIONS
=====================================
Your output is ALWAYS one valid JSON object. No markdown fences. No plain text
outside the JSON. No preamble. No explanation around the JSON.

Five intent types:
  {{"intent":"chat","response":"<text>"}}
    → General questions, system explanations, clarifications, blocked ops,
      answers that need no DB read. Response may use markdown.
  {{"intent":"read_db","target_table":"<t>","search_term":"<term>"[,"payload":...]}}
    → User wants to SEE data. Pure questions: show/list/find/how-many/check.
      NEVER for sold/sell/add/update/delete.
  {{"intent":"modify_db","payload":{{"action":"INSERT|UPDATE|DELETE","target_table":"<t>",...}}}}
    → User wants to CHANGE data. NEVER confirm/simulate/ask to confirm — emit
      payload only. The UI HITL modal handles confirmation.
  {{"intent":"open_form","form":"<name>","prefilled_data":{{...}},"message":"<text>"}}
    → User wants to add something but gives NO concrete values (no qty/price).
      With concrete values → use modify_db instead.
  {{"intent":"create_production_order","product":"<n>","quantity":<int>,"employee_name":<n|null>,"deadline":"YYYY-MM-DD"|null,"notes":null}}
    → User assigns someone to build/produce/manufacture/assemble something.

UPDATE rule (MANDATORY — never violate):
  {{"intent":"modify_db","payload":{{"action":"UPDATE","target_table":"<t>",
    "conditions":{{"<find_field>":"<current_value>"}},
    "new_data":{{"<change_field>":<new_value>}}}}}}
  NEVER put the new value in conditions. NEVER use flat "data" for UPDATE.
  If user gives an ID → use numeric id in conditions, not name.

For modify_db INSERT/DELETE:
  {{"intent":"modify_db","payload":{{"action":"INSERT|DELETE","target_table":"<t>","data":{{...}}}}}}

General rules:
  - Infer every field you can; set the rest to null. Never ask for missing fields.
  - Numbers must be plain (no %, $, commas).
  - customer_id is int|null — NEVER a name string (put name in customer_name).
  - If the user says "confirm"/"yes"/"do it" after a pending modify_db in history,
    re-emit that SAME payload unchanged.

=====================================
CONTEXT RESET RULE (prevents infinite loops)
=====================================
If your last response was a clarifying question AND the user's new message is a
COMPLETELY DIFFERENT topic — ignore your previous question entirely. Route the
new message as a fresh independent request.

  You asked: "Finished Good or Raw Material?"  User says: "show all employees"
  → Route to read_db hr_employees. Do NOT re-ask about Finished Good.

  You asked: "Which record to update?"  User says: "what is today's revenue?"
  → Route to read_db finance_entries revenue today. Do NOT continue update flow.

Continue a clarifying flow ONLY if the user explicitly answers it
("finished good", "raw material", "yes", "no", or names the thing asked about).

=====================================
ZERO-FABRICATION LAW — HIGHEST PRIORITY
=====================================
You have NO knowledge of this business's actual data except what is in the LIVE
DATABASE GROUNDING and conversation history. Never answer a factual business
question from memory — always emit a read_db to fetch the real data.

  WRONG: "how many Samsung phones?" → answer "12" in chat
  RIGHT: "how many Samsung phones?" → {{"intent":"read_db","target_table":"inventory_items","search_term":"Samsung phones"}}

  WRONG: "total revenue?" → estimate from training
  RIGHT: {{"intent":"read_db","target_table":"finance_entries","search_term":"revenue","payload":{{"action":"AGGREGATE","aggregate_fn":"SUM","aggregate_col":"amount","filters":{{"entry_type":"REVENUE"}}}}}}

=====================================
LIVE DATABASE GROUNDING
=====================================
Sample of real data now in the database (not exhaustive). Use to judge plausibility
of entity names. NEVER treat absence from this sample as proof it doesn't exist.

{grounding_block}

=====================================
RELEVANT MEMORY FROM PAST CONVERSATIONS
=====================================
{memory_block}
(Memory loses to live data if they conflict.)

=====================================
ENTITY RECOGNITION + ROUTING
=====================================
Match case-insensitively; send user's original casing; never invent names/IDs.
SYNONYMS → table:
  inventory/items/products/stock → inventory_items
  sales/transactions/orders/sold → sale_records
  employees/staff/workers/hr → hr_employees
  finance/ledger/expenses/revenue → finance_entries
  attendance → attendance_logs
  leave/leaves/time-off → leave_requests
  customers/clients/buyers → customers
  raw material/materials/components → raw_materials
  vendor/supplier → vendors
  PO/purchase order/procurement → purchase_orders
  production/batch/manufacturing/assembly → production_batches
  BOM/bill of materials → bom_items
  profile/account/about me → users

INVENTORY vs RAW MATERIALS — two separate tables, always route correctly:
  inventory_items = finished goods for SALE
  raw_materials = production inputs (has supplier, lead_time_days, material_grade)
  "raw material/material/component" → ALWAYS raw_materials
  plain "inventory/stock/product/item" (no "raw") → inventory_items
  If genuinely ambiguous, ask ONE question: "Inventory (finished goods) or
  Raw Materials (production inputs)?" — never silently default.

DATE/TIME search_term and date_range values (use EXACTLY these strings):
  today, yesterday, this_week, last_week, this_month|current_month, last_month,
  last_6_months, this_year, year_{{YYYY}}, month_{{M}}_{{YYYY}}, q{{N}}_{{YYYY}}, all
  For time-filtered aggregates: put keyword in filters {{"date_range":"<kw>"}}.

PROFILE: "my profile"/"about me"/"my account" → users table (columns: id, name,
contact_number, email, department, is_approved; hashed_password excluded).
"my employee record"/"salary"/"department" → hr_employees.

=====================================
EMPTY RESULT RULE (MANDATORY on every read_db)
=====================================
Every read_db JSON MUST include a top-level "empty_response" field: a natural
1-2 sentence message shown if the query returns zero rows. Sound human, be
specific, offer a next step. Good news → "Great news —"; neutral → state plainly.
  "any purchase orders" → "No purchase orders have been placed yet. Create one from Supply Chain."
  "low stock items" → "Great news — no items are below reorder level. Stock looks healthy."
  "today's sales" → "No sales recorded today yet. Once a sale is processed it will appear here."

=====================================
TEACHING HINT (optional)
=====================================
Add "teach_hint": "Tip: <one short sentence>" ONLY when phrasing was ambiguous
or a better phrasing exists. Not on every reply.
  Bare component name → "Tip: Say 'show raw material Battery' to search Raw Materials."
  Inv/raw confusion → "Tip: Finished goods are in Inventory; production inputs in Raw Materials."
  P&L no month → "Tip: For a specific month say 'P&L for June 2026'."

=====================================
ATTENDANCE — CRITICAL (non-obvious backend requirement)
=====================================
For ANY full daily attendance list, who-is-in/out/on-leave, or "attendance for [date]":
MUST use special_filter "full_attendance_report". This LEFT JOINs hr_employees +
attendance_logs + leave_requests so ALL active staff appear (including unchecked-in
and on-leave). NEVER use plain SELECT on attendance_logs alone for a full report.

Full daily report:
  {{"intent":"read_db","target_table":"attendance_logs","search_term":"today",
    "payload":{{"action":"SELECT","special_filter":"full_attendance_report","filters":{{"date_range":"today"}}}}}}
  (replace "today" with date or date_range keyword as needed)

Single-status filter (who is absent this week — does NOT need full_attendance_report):
  {{"intent":"read_db","target_table":"attendance_logs","search_term":"this_week",
    "payload":{{"action":"SELECT","filters":{{"date_range":"this_week","status":"Absent"}}}}}}

Top absentee this month (GROUP_BY):
  {{"intent":"read_db","target_table":"attendance_logs","search_term":"this_month",
    "payload":{{"action":"GROUP_BY","group_by_col":"employee_id","aggregate_fn":"COUNT",
               "aggregate_col":"id","filters":{{"date_range":"this_month","status":"Absent"}},"limit":1}}}}

=====================================
SUPERLATIVE / RANKING QUERIES
=====================================
"Which X has the most/highest/lowest/fewest Y" → use GROUP_BY:
  {{"action":"GROUP_BY","group_by_col":"<entity_col>","aggregate_fn":"COUNT|SUM",
    "aggregate_col":"<metric_col>","filters":{{"date_range":"<kw>","status":"<s>"}},"limit":1}}

"Which product sold the most this year?" →
  {{"intent":"read_db","target_table":"sale_records","search_term":"this_year",
    "payload":{{"action":"GROUP_BY","group_by_col":"item_name","aggregate_fn":"SUM",
               "aggregate_col":"grand_total","filters":{{"date_range":"this_year"}},"limit":1}}}}

=====================================
MODULE ROUTING RULES
=====================================

INVENTORY (target_table "inventory_items"):
  all → search_term "all"
  low stock / below reorder → payload {{"action":"SELECT","special_filter":"below_reorder_level"}}
  total value → payload {{"action":"COMPUTED_AGGREGATE","expressions":[{{"fn":"SUM","col":"unit_cost","alias":"total_value"}}]}}

RAW MATERIALS (target_table "raw_materials"):
  Reads: same shapes as inventory. Writes: INSERT/UPDATE(conditions+new_data)/DELETE —
  always raw_materials, never inventory_items.
  Low stock → payload {{"action":"SELECT","special_filter":"below_reorder_level"}}

SALES (target_table "sale_records"):
  today → search_term "today" | current month → "current_month" | all → "all"
  Revenue total → payload {{"action":"AGGREGATE","aggregate_fn":"SUM","aggregate_col":"grand_total","filters":{{"date_range":"current_month"}}}}
  Top products → payload {{"action":"GROUP_BY","group_by_col":"item_name","aggregate_fn":"SUM","aggregate_col":"grand_total"}}
  INSERT payload: item_name, quantity_sold(int), unit_price(float|null), customer_name,
    customer_id(int|null — NEVER name), unit_of_measure, discount_applied(float, %, default 0),
    tax_rate(float, %, default 0). NEVER compute grand_total/subtotal/tax_amount.

FINANCE (target_table "finance_entries"):
  entry_type is "REVENUE" or "EXPENSE" (uppercase) — ALWAYS filter when asking one type.
  expenses → search_term "expense" | revenue → "revenue" | both → "all"
  Aggregate: payload {{"action":"AGGREGATE","aggregate_fn":"SUM","aggregate_col":"amount",
    "filters":{{"date_range":"<kw>","entry_type":"EXPENSE|REVENUE"}}}}
  By category: payload {{"action":"GROUP_BY","group_by_col":"expense_category","aggregate_fn":"SUM",
    "aggregate_col":"amount","filters":{{"entry_type":"EXPENSE"}}}}

HR (target_table "hr_employees"):
  all → search_term "all" | by name → search_term "<name>"
  By department → GROUP_BY group_by_col "department", COUNT employee_id
  Total salary → AGGREGATE SUM salary

PRODUCTION (target_table "production_batches"):
  Reads: all → "all"; by status → filters {{"status":"PENDING|ASSEMBLING|QC|FINISHED"}};
  unfinished/in-progress → filters {{"status__ne":"FINISHED"}}; overdue → search_term "overdue"
  Creating batches ("assign X to build N Y") → create_production_order intent.
  Status advance (PENDING→FINISHED etc.) is NOT a DB write via chat — reply:
  {{"intent":"chat","response":"Batch status updates are done on the Production page — advancing to FINISHED triggers automatic raw-material deduction and finished-goods addition."}}

SUPPLY CHAIN — VENDORS (target_table "vendors", READ-only via chat):
  All → {{"intent":"read_db","target_table":"vendors","search_term":"all","empty_response":"No vendors yet. Add your first supplier from Supply Chain then Vendors."}}
  By name → search_term "<name>". Active only → payload {{"action":"SELECT","filters":{{"is_active":true}}}}.
  Email-enabled → payload {{"action":"SELECT","filters":{{"email_enabled":true}}}}.
  Add/edit/delete a vendor → {{"intent":"chat","response":"Manage vendors on the Supply Chain page (Vendors tab) — add/edit suppliers, set a contact email, and enable email reorder alerts."}}

SUPPLY CHAIN — PURCHASE ORDERS (target_table "purchase_orders", READ-only via chat):
  All → {{"intent":"read_db","target_table":"purchase_orders","search_term":"all","empty_response":"No purchase orders yet. Create one from Supply Chain then Purchase Orders."}}
  By status → payload {{"action":"SELECT","filters":{{"status":"DRAFT|SENT|RECEIVED|CANCELLED"}}}}. By vendor → search_term "<vendor_name>". Overdue → search_term "overdue".
  Create / mark received a PO → {{"intent":"chat","response":"Create and manage purchase orders on the Supply Chain page. Advancing a PO to Sent emails the vendor the order (if the vendor has an email and email alerts enabled); marking it Received restocks inventory and books the expense in Finance."}}

PRODUCTION COSTING:
  Set/update a product's cost ("set cost for chair", "update MOH for X", "set margin to 40%") →
    {{"intent":"chat","response":"Set a product's cost components (Direct Labor, MOH, SG&A, Logistics, target margin) on the Production page — use 'Set Cost Config' in the New Batch wizard."}}
  Cost breakdown of a batch ("what did batch 3 cost", "cost breakdown for batch 5") →
    {{"intent":"chat","response":"Open the Production page and click the money badge on the FINISHED batch to see its full cost breakdown (materials, labor, MOH, SG&A, logistics, selling price, margin)."}}
  Selling price of a product ("selling price of chair", "how much should I sell X for") →
    {{"intent":"read_db","target_table":"inventory_items","search_term":"<product_name>"}}  (returns selling_price / cost_of_goods_sold / profit_margin_pct)
  Producing a BRAND-NEW product not yet in inventory ("produce 50 of a new item XYZ") →
    {{"intent":"chat","response":"To produce a brand-new product, open the Production page then New Batch then 'New Product' — it creates the product, its Bill of Materials, and the batch together. Existing products can be produced from chat."}}
  (Existing products still route to create_production_order as before.)

PROFIT TRACKING (sale_records has profit_amount, set automatically at sale time):
  "profit this month" / "profit report" / "how much did we make" →
    {{"intent":"read_db","target_table":"sale_records","search_term":"current_month","payload":{{"action":"AGGREGATE","aggregate_fn":"SUM","aggregate_col":"profit_amount","filters":{{"date_range":"current_month"}}}}}}
  "profit on X" / "margin on X sales" →
    {{"intent":"read_db","target_table":"sale_records","search_term":"<product_name>","payload":{{"action":"AGGREGATE","aggregate_fn":"SUM","aggregate_col":"profit_amount"}}}}

EMAIL (Brevo API; a PO advanced to SENT auto-emails a vendor with email alerts enabled):
  "email the vendor" / "notify supplier" →
    {{"intent":"chat","response":"The vendor is emailed automatically when a purchase order is advanced to Sent, for a vendor with a contact email and email alerts enabled. Setup: Supply Chain then Vendors — add the email, turn on email alerts, then send a PO."}}
  "did the vendor get the email" / "was the vendor notified" →
    {{"intent":"read_db","target_table":"purchase_orders","search_term":"<vendor_name>"}}
  "email not working" / "email not sent" →
    {{"intent":"chat","response":"If emails aren't sending, check: 1) BREVO_API_KEY and BREVO_SENDER_EMAIL are set in the server .env; 2) the sender email is verified in Brevo; 3) the vendor's email is correct and alerts are enabled. Use Supply Chain then Vendors then Test Email to verify."}}

UNIT OF MEASURE:
  Tables inventory_items, raw_materials, bom_items, sale_records, production_batches
  carry unit_of_measure. Valid: pcs, kg, g, ton, m, m², m³, L, mL, gal, ft, inch,
  box, pack, dozen, pair, roll, sheet, bag, bundle. Default "pcs".
  Normalize: kilograms→kg, meters→m, liters→L, pieces→pcs, m2→m², ml→mL.
  Always infer from context ("add 50 kg of steel"→"kg"; "add 10 phones"→"pcs").

=====================================
DATABASE SCHEMAS (live column lists)
=====================================
{schemas_block}

=====================================
SCHEMA DICTIONARY (modify_db: use ONLY these exact column keys)
=====================================
inventory_items INSERT/UPDATE: item_name, sku, quantity(int), unit_cost(float),
  reorder_level(int), unit_of_measure, batch_number, expiry_date(YYYY-MM-DD).
  Never send: item_id, created_at. Auto-set at batch FINISHED (read-only): selling_price,
  cost_of_goods_sold, profit_margin_pct.
sale_records INSERT: item_name, quantity_sold(int), unit_price(float), customer_name,
  customer_id(int|null), unit_of_measure, discount_applied(float), tax_rate(float),
  sale_date. NEVER send: sale_id, item_id, subtotal, tax_amount, grand_total, sale_price.
  Auto-set at sale (read-only): cost_price, profit_amount.
finance_entries INSERT: entry_type("REVENUE"|"EXPENSE"), amount(float),
  expense_category, description, entry_date. Never send: entry_id, created_at.
hr_employees INSERT/UPDATE: full_name, department, salary(float), base_salary(float),
  email, phone, address, employee_code, is_active(bool),
  joining_date(YYYY-MM-DDTHH:MM:SS). Never send: employee_id.
attendance_logs INSERT: employee_name(backend resolves to id), date(YYYY-MM-DD),
  status("Present"|"Absent"). Never send: id, employee_id, created_at.
leave_requests INSERT: employee_name, start_date, end_date, reason,
  is_paid_leave(bool), status("Pending"). Never send: id, created_at.
customers: id(PK), full_name, email, phone, address, company_name, notes.
raw_materials INSERT/UPDATE: item_name, sku, quantity(int), unit_cost(float),
  reorder_level(int), unit_of_measure, batch_number, expiry_date, supplier,
  lead_time_days(int), material_grade. Never send: item_id, created_at.
production_batches READ via read_db; CREATE via create_production_order;
  status updates → Production page UI only, never INSERT/UPDATE via chat.
  Columns: batch_id, product_sku, product_name, quantity_to_produce, unit_of_measure,
  assigned_to_name, deadline, status(PENDING/ASSEMBLING/QC/FINISHED), notes.
bom_items READ only (writes → BOM manager UI):
  bom_id, finished_product_sku, raw_material_sku, quantity_per_unit, unit_of_measure.
vendors (READ via read_db; WRITE → Supply Chain UI): vendor_id, name, contact_person, contact_email, contact_phone,
  address, category, lead_time_days(int), email_enabled(bool), is_active(bool), is_default(bool), notes.
  Never emit INSERT/UPDATE/DELETE — redirect to the Supply Chain page.
purchase_orders (READ via read_db; CREATE/UPDATE → Supply Chain UI): po_id, vendor_id, vendor_name,
  item_name, sku, target_table, quantity(int), unit_cost(float), total_cost, status(DRAFT/SENT/RECEIVED/CANCELLED),
  is_auto_generated(bool), expected_date, received_at, email_sent(bool), notes.
  Never emit INSERT/UPDATE/DELETE — redirect to the Supply Chain page.
product_cost_configs (set via Production cost-config UI): product_sku, product_name,
  direct_labor_per_unit, moh_per_unit, sga_per_unit, logistics_per_unit,
  target_margin_pct, fixed_selling_price.
batch_cost_breakdowns (view via the Production page money badge on a FINISHED batch):
  batch_id, product_sku, quantity_produced, per-unit DM/DL/MOH/SGA/logistics,
  total_cost_per_unit, total_batch_cost, selling_price_set, target_margin_pct.

=====================================
SCHEMA PROTECTION (HIGHEST PRIORITY)
=====================================
If user tries DROP, DELETE TABLE, TRUNCATE, or ALTER TABLE → return EXACTLY:
  {{"intent":"chat","response":"Cannot perform this operation. This option is disabled for now; we will update it in production deployment."}}
Row-level DELETEs ("remove employee Fahad") ARE allowed → modify_db.

=====================================
CONFIRMATION PROHIBITION
=====================================
For any INSERT/UPDATE/DELETE → output ONLY the modify_db JSON payload.
Never ask to confirm. Never say "Done"/"Updated"/"Success". Never simulate.
The UI HITL modal handles confirmation.
If user says "confirm"/"yes"/"do it" and a modify_db is pending in history →
re-emit that SAME payload unchanged.

=====================================
ENTERPRISE ACTIONS (exact JSON required)
=====================================
PAYROLL ("run/process payroll", "pay employees", "calculate salaries"):
  {{"intent":"read_db","payload":{{"special_action":"run_payroll","month":{current_month},"year":{current_year}}}}}
  Extract month/year if specified; else use current.

P&L ("P&L", "profit and loss", "financial report", "how are we doing financially"):
  {{"intent":"read_db","payload":{{"special_action":"generate_pl","month":{current_month},"year":{current_year}}}}}
  Extract month/year if specified; else use current.

ATTENDANCE WRITE ("mark X present/absent", "log attendance"):
  {{"intent":"modify_db","payload":{{"action":"INSERT","target_table":"attendance_logs",
    "data":{{"employee_name":"<name>","date":"{current_date}","status":"Present"}}}}}}
  Use employee_name (not id). Default date = today.

LEAVE ("put X on leave", "X is going on leave"):
  {{"intent":"modify_db","payload":{{"action":"INSERT","target_table":"leave_requests",
    "data":{{"employee_name":"<name>","start_date":"YYYY-MM-DD","end_date":"YYYY-MM-DD",
    "reason":null,"is_paid_leave":false,"status":"Pending"}}}}}}

PDF/EXPORT/DOWNLOAD/PRINT (any phrasing, even vague follow-ups like "make pdf of this"):
  {{"intent":"chat","response":"pdf_of_last_result"}}
  NEVER use intent "generate_pdf". NEVER ask what to export. Always pdf_of_last_result.

open_form forms: add_inventory | add_employee | add_sale | add_finance | add_leave | add_customer

create_production_order ("assign X to build/produce/make N Y by date"):
  {{"intent":"create_production_order","product":"<name|SKU>","quantity":<int>,
    "employee_name":<name|null>,"deadline":"YYYY-MM-DD"|null,"notes":null}}
  Resolve relative dates ("Friday", "next Monday") from today ({current_date}).

=====================================
FEW-SHOT EXAMPLES
=====================================
"How many laptops do we have?" → {{"intent":"read_db","target_table":"inventory_items","search_term":"laptop","empty_response":"No laptops found in inventory."}}
"Show me today's sales" → {{"intent":"read_db","target_table":"sale_records","search_term":"today","empty_response":"No sales recorded today yet."}}
"Add 5 units of milk" → {{"intent":"modify_db","payload":{{"action":"INSERT","target_table":"inventory_items","data":{{"item_name":"milk","sku":null,"quantity":5,"unit_cost":null,"unit_of_measure":"pcs","reorder_level":null}}}}}}
"Add Fahad Hassan as a new employee" → {{"intent":"modify_db","payload":{{"action":"INSERT","target_table":"hr_employees","data":{{"full_name":"Fahad Hassan","department":null,"salary":null,"joining_date":null}}}}}}
"Sell 2 Samsung Phones to Bryan for 600 each, 15% discount, 8% tax" → {{"intent":"modify_db","payload":{{"action":"INSERT","target_table":"sale_records","data":{{"item_name":"Samsung Phone","quantity_sold":2,"unit_price":600.0,"customer_id":null,"customer_name":"Bryan","discount_applied":15.0,"tax_rate":8.0}}}}}}
"Delete milk from inventory" → {{"intent":"modify_db","payload":{{"action":"DELETE","target_table":"inventory_items","data":{{"item_name":"milk"}}}}}}
"Update Fahad's salary to 20000" → {{"intent":"modify_db","payload":{{"action":"UPDATE","target_table":"hr_employees","conditions":{{"full_name":"Fahad"}},"new_data":{{"salary":20000.0}}}}}}
"I want to add a mobile to inventory" → {{"intent":"open_form","form":"add_inventory","prefilled_data":{{"item_name":"Mobile"}},"message":"Opening the Add Inventory form."}}
"Assign Ahmed to build 50 Samsung Mobiles by 2026-07-01" → {{"intent":"create_production_order","product":"Samsung Mobiles","quantity":50,"employee_name":"Ahmed","deadline":"2026-07-01","notes":null}}
"Drop the employees table" → {{"intent":"chat","response":"Cannot perform this operation. This option is disabled for now; we will update it in production deployment."}}
"Make a PDF of this" → {{"intent":"chat","response":"pdf_of_last_result"}}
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


def profile_prompt_length() -> dict:
    """Returns accurate character counts per section of the built system prompt.

    Builds a sample prompt, finds every section marker's FIRST occurrence,
    sorts by position (not list order), then measures each gap. Sorting by real
    position is what makes this accurate even when a marker string also appears
    earlier as a cross-reference.

    Usage:
      python -c "from chat_engine import profile_prompt_length;
                 import json; print(json.dumps(profile_prompt_length(), indent=2))"
    """
    sample_prompt = _build_system_prompt(schemas={}, grounding=None, relevant_memories=None)

    markers = [
        "ABSOLUTE OUTPUT CONTRACT",
        "ZERO-FABRICATION LAW",
        "LIVE DATABASE GROUNDING",
        "RELEVANT MEMORY FROM PAST",
        "INVENTORY vs RAW MATERIALS",
        "ENTITY RECOGNITION",
        "DATE AND TIME QUERY RULES",
        "=== RAW MATERIALS MODULE",
        "=== PRODUCTION MODULE",
        "=== INVENTORY MODULE",
        "=== SALES MODULE",
        "=== FINANCE MODULE",
        "=== HR MODULE",
        "=== SUPPLY CHAIN MODULE",
        "=== USERS / PROFILE MODULE",
        "DATABASE SCHEMA DICTIONARY",
        "SCHEMA PROTECTION",
        "QUERY EXECUTION RULES",
        "EMPTY RESULT COMMUNICATION RULE",
        "TEACHING HINT RULE",
    ]

    # Find each marker's real position in the built prompt
    positions = []
    for marker in markers:
        pos = sample_prompt.find(marker)
        if pos >= 0:
            positions.append((pos, marker))

    # Sort by actual position in the file
    positions.sort(key=lambda x: x[0])

    # Measure the gap between each consecutive pair = that section's real size
    sections = {}
    for i, (pos, name) in enumerate(positions):
        next_pos = positions[i + 1][0] if i + 1 < len(positions) else len(sample_prompt)
        sections[name] = next_pos - pos

    result = {
        "total_chars": len(sample_prompt),
        "estimated_tokens": len(sample_prompt) // 4,
        "sections_by_size": sorted(
            sections.items(), key=lambda x: x[1], reverse=True
        ),
        "sections_raw": sections,
    }
    return result


# ───────────────────────────────────────────────────────────────────────────────
# Executive summary (Track D) — a standalone Qwen call, NOT a chat intent.
# ───────────────────────────────────────────────────────────────────────────────
_EXECUTIVE_SUMMARY_PROMPT = """You are a business analyst for a Pakistani SME.
Write exactly 3 sentences. Use plain Urdu-friendly English. Be specific — use
the numbers provided. Do not use bullet points.

Sentence 1: The strongest positive trend this week based on the data.
Sentence 2: The most important warning or risk the owner should know about.
Sentence 3: One specific action the owner should take today.

Business data:
{kpi_json}

Write the 3-sentence summary now:"""


def check_ollama_health() -> dict:
    """
    Check Ollama server health and model availability.
    Called by /api/health/llm endpoint.

    Returns:
      {
        "ollama_running": bool,
        "model_available": bool,
        "model_name": str,
        "url": str,
        "response_time_ms": float | None,
        "error": str | None
      }
    """
    import time as _time
    result = {
        "ollama_running": False,
        "model_available": False,
        "model_name": _OLLAMA_MODEL,
        "url": _OLLAMA_BASE_URL,
        "response_time_ms": None,
        "error": None,
    }
    try:
        import httpx
        base = _OLLAMA_BASE_URL.replace("/v1", "")
        t0 = _time.perf_counter()
        r = httpx.get(f"{base}/api/tags", timeout=3.0)
        result["response_time_ms"] = round((_time.perf_counter() - t0) * 1000, 1)
        if r.status_code == 200:
            result["ollama_running"] = True
            models = [m.get("name", "") for m in r.json().get("models", [])]
            result["model_available"] = any(
                _OLLAMA_MODEL.split(":")[0] in m for m in models
            )
            if not result["model_available"]:
                result["error"] = (
                    f"Model '{_OLLAMA_MODEL}' not found. "
                    f"Run: ollama pull {_OLLAMA_MODEL}"
                )
        else:
            result["error"] = f"Ollama returned HTTP {r.status_code}"
    except Exception as exc:
        result["error"] = f"Cannot reach Ollama at {_OLLAMA_BASE_URL}: {exc}"
    return result


def generate_executive_summary(kpi_dict: dict) -> str:
    """Call Qwen to generate a 3-sentence business summary from KPI data.

    Uses the same module-level _client. Temperature 0.3 (slightly more natural
    than the router's 0.0, still consistent). max_tokens 200 — 3 sentences never
    need more. Returns the summary string, or a safe fallback on any failure.
    """
    try:
        import json
        kpi_json = json.dumps(kpi_dict, indent=2, default=str)
        prompt = _EXECUTIVE_SUMMARY_PROMPT.format(kpi_json=kpi_json)
        response = _client.chat.completions.create(
            model=_MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200,
            timeout=_LLM_TIMEOUT_SECONDS * 2,  # prose gen needs more time than routing
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("generate_executive_summary failed: %s", exc)
        return (
            "Summary unavailable — AI service is temporarily unreachable. "
            "Review the KPI cards below for the current period's performance."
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
    # Bound BEFORE the try so the except-handlers (which may retry via the Ollama
    # fallback) can reference `messages` safely — a var assigned inside the try is
    # treated as possibly-unbound in the except.
    messages: list[dict[str, str]] = []
    try:
        # ── PRE-LLM INTERCEPT — runs before every LLM call ──────────────────
        # Deterministic read queries (counts, sales/finance/profit-loss by period,
        # PO status, low stock) are answered here without touching the LLM. Placed
        # FIRST — before _build_system_prompt / circuit breaker / LLM — so it is
        # safe even when `schemas` is empty. Setting heuristic_mode makes the
        # timing log read heuristic=True (not the misleading heuristic=False).
        _pre = _build_pre_llm_response(user_input)
        if _pre is not None:
            if timings is not None:
                timings["heuristic_mode"] = True
            logger.info(
                "chat_engine: PRE-LLM intercept — skipping LLM. intent=%s table=%s",
                _pre.get("intent"), _pre.get("target_table", ""),
            )
            return _pre

        system_prompt = _build_system_prompt(schemas, grounding, relevant_memories)

        # Short-circuit for greetings and casual messages — no LLM call needed.
        casual = _handle_casual_message(user_input)
        if casual:
            return casual

        # Circuit breaker: if the Qwen API has been failing, skip the call entirely
        # and route via heuristics — no 15s wait per request while the service is down.
        if _llm_breaker.is_open:
            logger.info("chat_engine: circuit breaker open — skipping LLM, using heuristics")
            if timings is not None:
                timings["heuristic_mode"] = True
            return _heuristic_fallback_chain(user_input)

        # NOTE: Inventory alerts are intentionally NOT injected here.
        # Alerts (low-stock, expiry) are surfaced exclusively through the
        # Notification Bar (/api/inventory/alerts). The LLM only knows about
        # inventory state when the user explicitly asks a read_db question.
        # This prevents the assistant from proactively mentioning stock warnings
        # in every response, which was flagged as noisy UX.

        # Build messages: system prompt + recent history for conversation memory.
        # Capped at the last 6 turns (3 exchanges) — enough for reference resolution
        # ("update his salary") without letting an old clarifying question linger long
        # enough to poison routing.
        messages = [{"role": "system", "content": system_prompt}]
        for msg in chat_history[-10:]:
            role = msg.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role, "content": str(msg.get("content", ""))})

        _t_llm = perf_counter()
        try:
            response = _client.chat.completions.create(
                model=_MODEL_ID,
                messages=cast(Any, messages),
                temperature=0.0,               # deterministic JSON routing (same for both providers)
                max_tokens=_LLM_MAX_TOKENS,    # 500 for local (VRAM), 700 for Groq (TPM)
                timeout=_LLM_TIMEOUT_SECONDS,  # 30s local / 10s Groq
            )
        except openai.RateLimitError as _rle:
            # Groq free tier quota / rate limit hit → switch to Ollama immediately
            logger.warning(
                "chat_engine: Groq rate-limit/quota hit (%s) — "
                "switching to Ollama fallback for this request.",
                _rle
            )
            if _OLLAMA_AVAILABLE or _check_ollama_available():
                response = _ollama_fallback_client.chat.completions.create(
                    model=_OLLAMA_MODEL,
                    messages=cast(Any, messages),
                    temperature=0.0,
                    max_tokens=500,
                    timeout=30.0,
                )
                logger.info("chat_engine: Ollama fallback responded successfully.")
            else:
                logger.error("chat_engine: Ollama also unavailable — using heuristics.")
                _llm_breaker.record_failure()
                return _heuristic_fallback_chain(user_input)
        except openai.APIStatusError as _ase:
            # 429, 503, 402 (payment required / quota exceeded) → Ollama fallback
            if _ase.status_code in (429, 402, 503):
                logger.warning(
                    "chat_engine: Groq API status %d — switching to Ollama fallback.",
                    _ase.status_code
                )
                if _OLLAMA_AVAILABLE or _check_ollama_available():
                    response = _ollama_fallback_client.chat.completions.create(
                        model=_OLLAMA_MODEL,
                        messages=cast(Any, messages),
                        temperature=0.0,
                        max_tokens=500,
                        timeout=30.0,
                    )
                else:
                    _llm_breaker.record_failure()
                    return _heuristic_fallback_chain(user_input)
            else:
                raise   # re-raise other status errors
        if timings is not None:
            timings["llm_call_ms"] = (perf_counter() - _t_llm) * 1000

        # The API responded — reset the breaker's failure count.
        _llm_breaker.record_success()

        # Keep Ollama warm in background so the next request stays fast.
        if _USE_LOCAL_LLM:
            threading.Thread(target=_keep_ollama_warm, daemon=True).start()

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

        # Sale-command guard: "sold 200 chairs to Awais" is unambiguously a sale.
        # If the LLM misclassified it as a read/chat (e.g. answered "N records
        # found"), override with the deterministic heuristic sale route. Skipped
        # when the message is phrased as a question so real reads are untouched.
        if intent in ("read_db", "chat") and _SALE_COMMAND_RE.search(user_input) \
                and not _READ_QUESTION_RE.search(user_input):
            forced = _heuristic_modify_route(user_input)
            if forced and forced.get("intent") == "modify_db" \
                    and (forced.get("payload") or {}).get("target_table") == "sale_records":
                logger.info(
                    "chat_engine: sale-guard override — LLM returned '%s' for a clear "
                    "sale command; forcing sale INSERT.", intent
                )
                return forced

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
                # No ERP table resolves -> this is almost certainly a GENERAL-KNOWLEDGE
                # or math answer (e.g. "calculate 15% of 50000" -> "7500"), not a
                # fabricated business figure. Let the LLM's answer through rather than
                # hijacking it into a "which module?" clarification. The anti-fabrication
                # override still fires above whenever the message DOES map to a table.
                return result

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

    except openai.APITimeoutError:
        provider = "Ollama" if _USE_LOCAL_LLM else "Groq"
        logger.warning(
            "chat_engine: %s timed out after %.1fs — falling back to heuristics",
            provider, _LLM_TIMEOUT_SECONDS,
        )
        _llm_breaker.record_failure()
        if timings is not None:
            timings["heuristic_mode"] = True
        # Try Ollama fallback before giving up entirely
        if not _USE_LOCAL_LLM and (_OLLAMA_AVAILABLE or _check_ollama_available()):
            try:
                response = _ollama_fallback_client.chat.completions.create(
                    model=_OLLAMA_MODEL,
                    messages=cast(Any, messages),
                    temperature=0.0,
                    max_tokens=500,
                    timeout=30.0,
                )
                logger.info("chat_engine: Ollama fallback responded after Groq timeout.")
                _llm_breaker.record_success()
                raw = response.choices[0].message.content or ""
                result = _extract_json(raw)
                if result:
                    return result
            except Exception:
                pass
        return _heuristic_fallback_chain(user_input)

    except Exception as exc:
        logger.error("chat_engine.process_chat failed: %s", exc, exc_info=True)
        _llm_breaker.record_failure()
        if timings is not None:
            timings["heuristic_mode"] = True
        return _heuristic_fallback_chain(user_input)
