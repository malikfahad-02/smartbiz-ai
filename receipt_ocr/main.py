"""
main.py - FastAPI Gateway for SmartBiz AI.

Exposes the receipt OCR pipeline, chat engine, and database execution
as REST endpoints consumed by the React frontend.

Run:
    cd D:/FYP/receipt_ocr
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx as _httpx
from contextlib import asynccontextmanager
from datetime import datetime, date
from datetime import datetime as dt
from tz_utils import local_now
from typing import Any

from fastapi import Body, BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text

from app import (
    get_extractor,
    run_ocr,
    run_agent,
    handle_chat,
    execute_action,
)
from hitl_ui import validate_action_payload
from database_agent import engine, init_db, User, HREmployee, AttendanceLog, Customer, AIFeedback, get_password_hash, verify_password, get_session, save_chat_message, get_recent_chat_history, cleanup_old_chats
from memory_service import should_store_as_memory, store_memory
from unit_constants import VALID_UNITS, UNIT_LABELS, UNIT_GROUPS, DEFAULT_UNIT
from sqlmodel import select, func, col
from database_execution import lookup_unit_costs
from db_utils import (
    ALLOWED_TABLES,
    JOIN_MAP,
    get_table_columns,
    build_where_clause,
    get_low_stock_alerts,
    get_expiry_alerts,
    get_raw_material_alerts,
)
from payroll_service import execute_monthly_payroll
from finance_service import generate_profit_and_loss, get_top_products
from admin_service import get_approved_leaves, update_user_profile, change_user_password
from auth_middleware import (
    create_access_token, get_current_user,
    require_admin, require_manager, require_finance,
    require_hr_read, require_sales, require_any_staff,
    user_has_role,
)
import production_service
import scm_service
import cost_service
import email_service
import audit_service
import executive_service
from chat_engine import generate_executive_summary
from database_agent import AuditLog, SaleRecord, Vendor, PurchaseOrder, UniversalCostConfig, ProductCostConfig, BatchCostBreakdown
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest

logger = logging.getLogger(__name__)


def _daily_summary_job():
    """Background job: regenerate the executive summary at 08:00 daily so the
    morning's first dashboard load is served instantly from cache."""
    try:
        kpis = executive_service.get_all_kpis(range_key="week")
        summary = generate_executive_summary(kpis)
        with get_session() as db_session:
            executive_service.cache_summary(summary, kpis, db_session)
        logger.info("Daily executive summary regenerated at 08:00.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Daily executive summary job failed: %s", exc)


# ============================================================================
# Lifespan - warm up DB on startup
# ============================================================================

async def _warm_up_models() -> None:
    """
    Pre-load embedding model and Ollama weights into memory so the first user
    chat request responds in ~10s not ~120s. Runs in the background at startup
    and never blocks the server — every step is guarded and only logs on failure.
    """
    import logging as _log
    _w = _log.getLogger("warmup")

    # 1. Warm up sentence-transformers embedding model. embed_text() loads the
    #    model synchronously, so run it in a thread — never block the event loop.
    try:
        from embedding_service import embed_text
        await asyncio.to_thread(embed_text, "warm up")
        _w.info("warmup: embedding model loaded OK")
    except Exception as exc:  # noqa: BLE001
        _w.warning("warmup: embedding model warm-up failed — %s", exc)

    # 2. Ping Ollama to load Qwen weights (local only). On cloud (Railway) the
    #    provider is Groq (USE_LOCAL_LLM=false) and there is no Ollama — skip it.
    _use_local = os.environ.get("USE_LOCAL_LLM", "false").lower() == "true"
    if _use_local:
        ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        ollama_base = ollama_url.replace("/v1", "")
        model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        try:
            async with _httpx.AsyncClient() as client:
                await client.post(
                    f"{ollama_base}/api/generate",
                    json={
                        "model": model,
                        "prompt": "",          # empty prompt = just load weights
                        "keep_alive": "10m",   # keep model in memory for 10 min
                    },
                    timeout=120.0,             # allow full load time
                )
            _w.info("warmup: Ollama model '%s' loaded into memory OK", model)
        except Exception as exc:  # noqa: BLE001
            _w.warning(
                "warmup: Ollama warm-up failed (%s) — first chat request will be slow",
                exc,
            )
    else:
        _w.info("warmup: USE_LOCAL_LLM=false — skipping Ollama warmup (using Groq)")


@asynccontextmanager
async def lifespan(application: FastAPI):
    logger.info("SmartBiz AI API starting up...")
    init_db()

    # Start model warm-up in background (non-blocking) to kill the cold-start delay.
    asyncio.create_task(_warm_up_models())
    logger.info("startup: model warm-up started in background")

    # ── LLM provider startup check ────────────────────────────────────────────
    use_local = os.environ.get("USE_LOCAL_LLM", "false").lower() == "true"
    if use_local:
        import httpx as _httpx
        ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        ollama_base = ollama_url.replace("/v1", "")
        try:
            r = _httpx.get(f"{ollama_base}/api/tags", timeout=3.0)
            models = [m["name"] for m in r.json().get("models", [])]
            if any("qwen2.5" in m for m in models):
                logger.info(
                    "startup: Ollama OK — qwen2.5:7b is available at %s",
                    ollama_url
                )
            else:
                logger.warning(
                    "startup: Ollama is running but qwen2.5:7b NOT found. "
                    "Run: ollama pull qwen2.5:7b"
                )
        except Exception:
            logger.error(
                "startup: Ollama is NOT running at %s. "
                "SmartBiz AI chatbot will fall back to heuristics only. "
                "Fix: open a terminal and run: ollama serve",
                ollama_url
            )
    else:
        groq_key = os.environ.get("GROQ_API_KEY", "")
        if groq_key:
            logger.info("startup: Groq API key found — using Llama 3.3-70B")
        else:
            logger.error(
                "startup: GROQ_API_KEY not set in .env and USE_LOCAL_LLM=false. "
                "Chatbot will not work. Set GROQ_API_KEY or set USE_LOCAL_LLM=true."
            )

    # Brevo email configuration check — surfaces the most common setup miss.
    if email_service.is_configured():
        logger.info("Email: Brevo API configured — vendor PO emails enabled.")
    else:
        logger.warning(
            "Email: BREVO_API_KEY/BREVO_SENDER_EMAIL not set — vendor reorder emails "
            "are disabled (POs still work). Add them to .env to enable."
        )
    # Profile the system prompt once at startup so we can track its size over time.
    try:
        from chat_engine import profile_prompt_length
        profile = profile_prompt_length()
        by_size = profile.get("sections_by_size") or []
        largest = f"{by_size[0][0]} ({by_size[0][1]} chars)" if by_size else "unknown"
        _llm_label = ("qwen2.5:7b via Ollama (local)" if use_local
                      else "llama-3.3-70b-versatile via Groq API")
        logger.info(
            "SmartBiz AI starting — LLM: %s | "
            "OCR: EasyOCR + LayoutLMv3 via HuggingFace | "
            "Prompt: %d chars (~%d tokens). Largest section: %s",
            _llm_label,
            profile["total_chars"], profile["estimated_tokens"], largest,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Prompt profiling failed: %s", e)
    # Seed the live grounding cache so chat has real entity names from the first
    # request (rather than starting empty). Never blocks startup — fully guarded.
    try:
        from live_cache import refresh_all
        refresh_all()
        logger.info("Live grounding cache primed at startup.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Live cache prime at startup failed (continuing): %s", exc)

    # Supply-chain auto-reorder background job. Fully guarded: a scheduler failure
    # (e.g. bad timezone) must NOT crash startup — the app runs without it.
    application.state.scheduler = None
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.interval import IntervalTrigger
        from apscheduler.triggers.cron import CronTrigger
        scheduler = BackgroundScheduler(timezone="UTC")  # explicit tz — avoids tzlocal issues
        scheduler.add_job(
            scm_service.run_auto_reorder,   # the job itself never raises
            trigger=IntervalTrigger(hours=24),
            id="scm_auto_reorder",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        # Track D: regenerate the executive summary every morning at 08:00 Karachi time
        # so the first page load of the day is served instantly from cache.
        scheduler.add_job(
            _daily_summary_job,
            trigger=CronTrigger(hour=8, minute=0, timezone="Asia/Karachi"),
            id="daily_executive_summary",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        scheduler.start()
        application.state.scheduler = scheduler
        logger.info("Schedulers started (auto-reorder 24h + daily executive summary 08:00 PKT).")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Auto-reorder scheduler failed to start (continuing without it): %s", exc)

    yield

    # Clean shutdown of the scheduler.
    scheduler = getattr(application.state, "scheduler", None)
    if scheduler is not None:
        try:
            scheduler.shutdown(wait=False)
            logger.info("Auto-reorder scheduler shut down.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scheduler shutdown error (ignored): %s", exc)
    logger.info("SmartBiz AI API shutting down.")


app = FastAPI(
    title="SmartBiz AI API",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================================
# CORS - allow React dev server
# ============================================================================

# Allowed origins: local dev + the deployed Vercel frontend. FRONTEND_URL is set
# in the Railway dashboard (e.g. https://smartbiz-ai.vercel.app); allow_origin_regex
# additionally permits every Vercel preview deployment (*.vercel.app).
_FRONTEND_URL = os.environ.get("FRONTEND_URL", "")
_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:3000",
]
if _FRONTEND_URL:
    _ALLOWED_ORIGINS.append(_FRONTEND_URL)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Audit context middleware — makes the current user available to service-layer
# functions (which never receive current_user directly) so their audit rows are
# attributed correctly. Decodes the JWT best-effort; it does NOT enforce auth
# (the route's Depends(get_current_user) still does that).
# ============================================================================

class AuditContextMiddleware(BaseHTTPMiddleware):
    """Sets user context in audit_service at the start of every request and
    clears it at the end, so service functions that don't receive current_user
    can still attribute their audit rows to the right user."""

    async def dispatch(self, request: StarletteRequest, call_next):
        user_id = None
        user_name = None
        try:
            auth_header = request.headers.get("Authorization", "")
            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
                from jose import jwt as jose_jwt
                from auth_middleware import SECRET_KEY, ALGORITHM
                payload = jose_jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
                user_id   = int(payload.get("sub", 0)) or None
                user_name = payload.get("name")
        except Exception:
            pass  # Unauthenticated / bad token — user context simply stays None.

        ip = request.client.host if request.client else None
        audit_service.set_request_context(user_id, user_name, ip)

        try:
            response = await call_next(request)
        finally:
            audit_service.clear_request_context()

        return response


app.add_middleware(AuditContextMiddleware)


# ============================================================================
# Request timing — logs duration of chat requests. Registered LAST so it is the
# OUTERMOST middleware (Starlette wraps later-added middleware around earlier
# ones), meaning it measures the TOTAL time including AuditContextMiddleware.
# ============================================================================

@app.middleware("http")
async def log_request_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    if "/api/chat" in str(request.url):
        logger.info(
            "REQUEST: %s %s -> %d in %.0fms",
            request.method, request.url.path,
            response.status_code, duration_ms,
        )
    return response


# ============================================================================
# Request / Response Models
# ============================================================================

class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    session_id: str = "default_user"


class ChatFeedbackRequest(BaseModel):
    message_id:      int | None = None
    session_id:      str
    user_query:      str
    ai_response:     str | None = None
    intent_detected: str | None = None
    target_table:    str | None = None
    feedback_type:   str = "wrong_answer"
    user_comment:    str | None = None


class ExecuteActionRequest(BaseModel):
    payload: Any  # list[dict] | dict


class LoginRequest(BaseModel):
    email: str
    password: str


class UserCreate(BaseModel):
    name: str
    contact_number: str = ""
    email: str
    password: str
    department: str = "Pending"
    role: str = "Cashier"  # client requests a role; Admin can override at approval


def _ok(data: Any) -> dict:
    """Wrap a successful response in the shape the frontend expects."""
    return {"success": True, "data": data}


def _serialize_row(row: dict) -> dict:
    """Convert datetime objects to ISO strings for JSON serialization."""
    out = {}
    for k, v in row.items():
        if isinstance(v, (datetime, date)):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


# ============================================================================
# POST /api/upload-receipt
# ============================================================================

@app.post("/api/upload-receipt")
async def upload_receipt(
    file: UploadFile = File(...),
    command: str = Form(""),
    current_user: dict = Depends(require_sales),
):
    """Full receipt pipeline: OCR -> Agent -> pending action payload."""
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")

        # Step 1: OCR
        ocr_result = run_ocr(image_bytes)

        # Step 2: Agent
        pending_action = run_agent(ocr_result, command)

        if pending_action is None:
            return _ok({
                "ocr_result": ocr_result,
                "pending_action": None,
                "agent_error": "AI agent could not parse the receipt. Try again.",
            })

        # Enrich each item in the data array with unit_cost from inventory DB
        if isinstance(pending_action, dict) and isinstance(pending_action.get("data"), list):
            pending_action["data"] = lookup_unit_costs(pending_action["data"])

        return _ok({
            "ocr_result": ocr_result,
            "pending_action": pending_action,
        })

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("upload-receipt failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# POST /api/chat
# ============================================================================

# Generic 403 detail (does not reveal the role hierarchy).
_ACCESS_DENIED = "Access denied. Contact your Admin if you need access to this resource."

# Role-agnostic chat denial (does not reveal the role hierarchy).
_CHAT_DENY = (
    "You don't have access to that information with your current role. "
    "Please contact your Admin if you need access to this data."
)

# Assistant responses containing any of these are clarifying questions — shown in
# the UI but NOT persisted to chat_messages, so they can't re-poison routing after
# a page reload (see the /api/chat save block).
_CLARIFICATION_MARKERS = (
    "should i add", "finished good or raw material", "which record",
    "which field would you like", "please specify", "could you clarify",
    "can you provide more detail", "which table", "what quantity",
)


@app.post("/api/chat")
async def chat(
    body: ChatRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(require_any_staff),
):
    """Chat with the SmartBiz AI assistant."""
    try:
        session_id = body.session_id or "default_user"
        role = current_user.get("role", "Cashier")

        with get_session() as db_session:
            # Prune messages older than 48 hours (lightweight — runs on every request)
            cleanup_old_chats(db_session)

            # Run LLM routing + DB read (if read_db intent)
            result = handle_chat(body.message, body.history, db_session=db_session, session_id=session_id)

        if result.get("intent") == "read_db":
            payload = result.get("payload", {})
            special = payload.get("special_action") if isinstance(payload, dict) else None

            # Special actions carry no target_table — guard them by role explicitly.
            if special == "run_payroll" and not user_has_role(current_user, "Admin"):
                result = {"intent": "chat", "response": _CHAT_DENY}
            elif special == "generate_pl" and not user_has_role(current_user, "Admin", "Manager", "Accountant"):
                result = {"intent": "chat", "response": _CHAT_DENY}
            elif special == "run_payroll":
                month = int(payload.get("month", local_now().month))
                year = int(payload.get("year", local_now().year))
                with get_session() as payroll_session:
                    payroll_result = execute_monthly_payroll(
                        month=month,
                        year=year,
                        db_session=payroll_session,
                    )
                audit_service.write_audit(
                    action=audit_service.AuditAction.PAYROLL_RUN, module="hr",
                    description=f"Payroll run: month={month} year={year} by '{current_user.get('name')}'",
                    after_state={
                        "month": month, "year": year,
                        "run_by": current_user.get("name"), "run_by_id": current_user.get("sub"),
                        "total_payroll": payroll_result.get("total_payroll"),
                        "employee_count": payroll_result.get("employee_count"),
                    },
                )
                result = {
                    "intent": "read_db",
                    "response": payroll_result["markdown"],                    "file_url": payroll_result.get("file_url"),                    "table_data": {
                        "title": f"Monthly Payroll — {local_now().strftime('%B %Y')}",
                        "columns": ["Employee", "Base Salary", "Deduct Days", "Deduction", "Final Payout"],
                        "rows": payroll_result.get("rows", []),
                        "summary_lines": [
                            f"Total Payroll: ${payroll_result['total_payroll']:,.2f}",
                            f"Employees Processed: {payroll_result['employee_count']}",
                        ],
                    },
                    "metadata": {
                        "total_payroll": payroll_result["total_payroll"],
                        "employee_count": payroll_result["employee_count"],
                    },
                }
            elif special == "generate_pl":
                month = int(payload.get("month", local_now().month))
                year = int(payload.get("year", local_now().year))
                with get_session() as finance_session:
                    pl = generate_profit_and_loss(
                        month=month,
                        year=year,
                        db_session=finance_session,
                    )
                result = {
                    "intent": "read_db",
                    "response": pl["markdown"],
                    "file_url": pl.get("file_url"),
                    "table_data": pl["table_data"],
                }

        # Role-aware data shield: never let restricted-table data reach a restricted
        # role via chat, even if the underlying query technically succeeded.
        _tt = result.get("target_table")
        if _tt:
            _cashier_block = {"hr_employees", "finance_entries", "purchase_orders",
                              "vendors", "raw_materials", "production_batches", "audit_log", "users"}
            _accountant_block = {"hr_employees", "production_batches", "raw_materials", "vendors"}
            if (role == "Cashier" and _tt in _cashier_block) or (role == "Accountant" and _tt in _accountant_block):
                result = {"intent": "chat", "response": _CHAT_DENY}

        result_dict: dict[str, Any] = dict(result)

        with get_session() as db_session:
            # Keep the response shape stable for the frontend.
            result_dict["proactive_alerts"] = []

            # Persist user turn and assistant turn in the same txn
            save_chat_message(session_id=session_id, role="user",
                              content=body.message, db_session=db_session)
            # Do NOT persist clarifying questions ("Should I add as Finished Good or
            # Raw Material?", "Which record...?"). They are shown in the UI but must
            # not survive into hydrated history, where they could re-poison routing
            # after a page reload. (open_form/modify_db previews are already excluded.)
            _resp_text = (result_dict.get("response") or "")
            _is_clarification = any(
                m in _resp_text.lower() for m in _CLARIFICATION_MARKERS
            )
            if result_dict.get("intent") in ("chat", "read_db", "system_file") \
                    and not _is_clarification:
                saved_assistant = save_chat_message(
                    session_id=session_id, role="assistant",
                    content=_resp_text, db_session=db_session)
                # Expose the assistant row's DB id so the frontend can attach a
                # thumbs-down flag to this specific response. id is populated by
                # the flush inside save_chat_message (pre-commit).
                result_dict["message_id"] = saved_assistant.id
            db_session.commit()

        # Phase 3.2: fire-and-forget long-term memory storage. Runs AFTER the HTTP
        # response is sent (BackgroundTasks), so it adds zero user-visible latency.
        # store_memory opens its own DB connection — safe once the request session
        # above has closed. Fully guarded: memory is never allowed to fail the chat.
        try:
            should, content, source_type = should_store_as_memory(body.message, result_dict)
            if should and content:
                background_tasks.add_task(
                    store_memory,
                    content=content,
                    source_type=source_type,
                    session_id=session_id,
                )
        except Exception:  # noqa: BLE001
            pass

        return _ok(result_dict)
    except Exception as exc:
        logger.exception("chat failed")
        return _ok({
            "intent": "chat",
            "response": "I understood the request, but encountered a data formatting error. Let's do this manually.",
            "payload": None,
            "proactive_alerts": [],
        })


@app.get("/api/chat/history/{session_id}")
def get_chat_history(session_id: str, current_user: dict = Depends(require_any_staff)):
    """Return chat messages from the last 48 hours for the given session."""
    with get_session() as db_session:
        messages = get_recent_chat_history(session_id=session_id, db_session=db_session)
    return {"session_id": session_id, "messages": messages}


# ============================================================================
# AI Feedback — thumbs-down on an AI response (append-only improvement log)
# ============================================================================

@app.post("/api/chat/feedback")
def submit_chat_feedback(body: ChatFeedbackRequest, current_user: dict = Depends(require_any_staff)):
    """Record one thumbs-down flag. Lightweight single insert — responds instantly."""
    with get_session() as session:
        feedback = AIFeedback(
            message_id      = body.message_id,
            session_id      = body.session_id,
            user_id         = int(current_user["sub"]),
            user_name       = current_user.get("name"),
            user_query      = body.user_query,
            ai_response     = body.ai_response,
            intent_detected = body.intent_detected,
            target_table    = body.target_table,
            feedback_type   = body.feedback_type,
            user_comment    = body.user_comment,
        )
        session.add(feedback)
        session.commit()
    return _ok({"flagged": True, "message": "Thank you — this helps improve SmartBiz AI."})


@app.get("/api/chat/feedback/stats")
def chat_feedback_stats(days: int = 30, current_user: dict = Depends(require_admin)):
    """Aggregated feedback patterns for the Admin AI-Feedback dashboard."""
    days = max(1, min(int(days), 365))
    with get_session() as session:
        conn = session.connection()
        window = f"created_at >= NOW() - INTERVAL '{days} days'"

        total_flags = conn.exec_driver_sql(
            f"SELECT COUNT(*) FROM ai_feedback WHERE {window}"
        ).scalar() or 0

        def grouped(column: str) -> list[dict]:
            rows = conn.exec_driver_sql(
                f"SELECT {column} AS label, COUNT(*) AS count FROM ai_feedback "
                f"WHERE {window} GROUP BY {column} ORDER BY count DESC"
            ).fetchall()
            return [{"label": r[0], "count": r[1]} for r in rows]

        by_feedback_type = grouped("feedback_type")
        by_intent        = grouped("intent_detected")
        by_target_table  = grouped("target_table")

        most_flagged = conn.exec_driver_sql(
            f"SELECT user_query, COUNT(*) AS times_flagged, MAX(created_at) AS last_flagged "
            f"FROM ai_feedback WHERE {window} "
            f"GROUP BY user_query ORDER BY times_flagged DESC LIMIT 20"
        ).fetchall()
        most_flagged_queries = [
            {"user_query": r[0], "times_flagged": r[1],
             "last_flagged": r[2].isoformat() if r[2] else None}
            for r in most_flagged
        ]

        recent = conn.exec_driver_sql(
            "SELECT id, message_id, session_id, user_id, user_name, user_query, "
            "ai_response, intent_detected, target_table, feedback_type, user_comment, created_at "
            "FROM ai_feedback ORDER BY created_at DESC LIMIT 10"
        ).fetchall()
        recent_flags = [
            {
                "id": r[0], "message_id": r[1], "session_id": r[2], "user_id": r[3],
                "user_name": r[4], "user_query": r[5], "ai_response": r[6],
                "intent_detected": r[7], "target_table": r[8], "feedback_type": r[9],
                "user_comment": r[10], "created_at": r[11].isoformat() if r[11] else None,
            }
            for r in recent
        ]

    return _ok({
        "period_days": days,
        "total_flags": total_flags,
        "by_feedback_type": by_feedback_type,
        "by_intent": by_intent,
        "by_target_table": by_target_table,
        "most_flagged_queries": most_flagged_queries,
        "recent_flags": recent_flags,
    })


# ============================================================================
# Health checks — DB connectivity (public) + LLM circuit breaker (admin)
# ============================================================================

@app.get("/api/health/db")
def health_db():
    """PUBLIC — monitoring systems need DB status without a token."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "database": "unreachable", "detail": str(e)}


@app.get("/api/health/llm")
def health_llm(current_user: dict = Depends(require_admin)):
    """Admin — current state of the Qwen LLM circuit breaker."""
    from chat_engine import _llm_breaker
    return _llm_breaker.state()


# ============================================================================
# GET /api/inventory/alerts
# ============================================================================

@app.get("/api/inventory/alerts")
def get_inventory_alerts(current_user: dict = Depends(require_any_staff)):
    """Return merged expiry + low-stock alerts for the UI notification bar.

    Expiry alerts are sorted nearest-first and appear before low-stock alerts
    so the most urgent items are always at the top of the dropdown.
    """
    with get_session() as db_session:
        expiry_alerts    = get_expiry_alerts(db_session)    # 📅 nearest expiry first
        low_stock_alerts = get_low_stock_alerts(db_session) # 📦
    all_alerts = expiry_alerts + low_stock_alerts
    return {"alerts": all_alerts, "total": len(all_alerts)}


# ============================================================================
# GET /api/raw-materials/alerts
# ============================================================================

@app.get("/api/raw-materials/alerts")
def get_raw_materials_alerts(current_user: dict = Depends(get_current_user)):
    """Return merged expiry + low-stock alerts for raw materials (mirrors
    /api/inventory/alerts but queries the raw_materials table)."""
    with get_session() as db_session:
        alerts = get_raw_material_alerts(db_session)
    # Keep expiry (critical) first, then low-stock — consistent with inventory alerts.
    alerts.sort(key=lambda a: 0 if a.get("type") == "expiry" else 1)
    return {"alerts": alerts, "total": len(alerts)}


# ============================================================================
# POST /api/execute-action
# ============================================================================

@app.post("/api/execute-action")
async def execute_confirmed(body: ExecuteActionRequest, current_user: dict = Depends(require_sales)):
    """Execute a user-confirmed HITL action payload."""
    try:
        payload = body.payload
        role = current_user.get("role", "Cashier")

        # ── Production order (Track B3): dedicated HITL action ───────────────
        if isinstance(payload, dict) and payload.get("action_type") == "create_production_batch":
            # Cashiers may only confirm sales — production is Manager/Admin.
            if role == "Cashier":
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
            p = payload.get("payload", payload)
            deadline = None
            if p.get("deadline"):
                try:
                    deadline = date.fromisoformat(str(p["deadline"])[:10])
                except ValueError:
                    deadline = None
            batch = production_service.create_batch(
                product_sku=p["product_sku"],
                quantity_to_produce=p["quantity_to_produce"],
                assigned_to_id=p.get("assigned_to_id"),
                deadline=deadline,
                notes=p.get("notes"),
                created_by_id=int(current_user["sub"]),
            )
            return _ok({
                "success": True,
                "message": f"Production batch created: {p['quantity_to_produce']}x {p.get('product_name', '')}",
                "batch": batch,
            })

        validation = validate_action_payload(payload)
        if not validation["ok"]:
            raise HTTPException(status_code=400, detail=validation["message"])

        cleaned = validation["payload"]

        # ── Table-level write restrictions by role ───────────────────────────
        # cleaned is a single action dict or a list of them; check every action.
        for _act in (cleaned if isinstance(cleaned, list) else [cleaned]):
            if not isinstance(_act, dict):
                continue
            target = _act.get("target_table", "")
            # Cashiers may only write to sale_records via HITL confirm.
            if role == "Cashier" and target not in ("sale_records",):
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
            # Only Admin may modify employee salary fields.
            if role == "Manager" and target == "hr_employees":
                changed = set((_act.get("data") or {}).keys()) | set((_act.get("new_data") or {}).keys())
                if changed & {"salary", "base_salary"}:
                    raise HTTPException(status_code=403,
                                        detail="Only Admin can modify employee salary data.")

        result = execute_action(cleaned)
        return _ok(result)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("execute-action failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# GET /api/data/{table}
# ============================================================================

# Per-table read access by role. A table absent from this map is readable by any
# approved staff. This is the table-level layer on top of the route dependency.
TABLE_ROLE_MAP: dict[str, list[str]] = {
    "users":              ["Admin"],
    "audit_log":          ["Admin"],
    "chat_memories":      ["Admin"],
    "hr_employees":       ["Admin", "Manager"],
    "leave_requests":     ["Admin", "Manager"],
    "attendance_logs":    ["Admin", "Manager"],
    "raw_materials":      ["Admin", "Manager"],
    "production_batches": ["Admin", "Manager"],
    "bom_items":          ["Admin", "Manager"],
    "vendors":            ["Admin", "Manager", "Accountant"],
    "finance_entries":    ["Admin", "Manager", "Accountant"],
    "purchase_orders":    ["Admin", "Manager", "Accountant"],
    "sale_records":       ["Admin", "Manager", "Accountant"],
    "inventory_items":    ["Admin", "Manager", "Cashier", "Accountant"],
    "customers":          ["Admin", "Manager", "Cashier", "Accountant"],
    "chat_messages":      ["Admin", "Manager", "Cashier", "Accountant"],
}


@app.get("/api/data/{table}")
async def get_data(table: str, search: str = "", current_user: dict = Depends(require_any_staff)):
    """Fetch rows from an ERP table as JSON array."""
    if table not in ALLOWED_TABLES:
        raise HTTPException(
            status_code=400,
            detail="Unknown table. Allowed: " + str(sorted(ALLOWED_TABLES)),
        )

    # ── Table-level role enforcement ─────────────────────────────────────────
    user_role = current_user.get("role", "Cashier")
    allowed_roles_for_table = TABLE_ROLE_MAP.get(table)
    if allowed_roles_for_table and user_role not in allowed_roles_for_table:
        # Names the table + the caller's own role (no hierarchy leaked).
        raise HTTPException(
            status_code=403,
            detail=f"Your role ({user_role}) does not have access to {table}. "
                   f"Contact your Admin if you need this data.",
        )

    try:
        actual_cols = get_table_columns(engine, table)
        if not actual_cols:
            return _ok([])

        select_parts = [table + "." + col for col in actual_cols]

        join_info = JOIN_MAP.get(table, {})
        extra_cols = join_info.get("extra_columns", [])
        select_parts.extend(extra_cols)
        join_clause = join_info.get("join_clause", "")

        if search.strip():
            where_sql, params = build_where_clause(table, search.strip())
        else:
            where_sql, params = "1=1", {}

        sql = text(
            "SELECT " + ", ".join(select_parts) + " "
            "FROM " + table + " "
            + join_clause + " "
            "WHERE " + where_sql + " "
            "ORDER BY 1 DESC LIMIT 200"
        )

        with engine.connect() as conn:
            result = conn.execute(sql, params)
            col_names = list(result.keys())
            rows = result.fetchall()

        data = [_serialize_row(dict(zip(col_names, row))) for row in rows]

        # ── Column filtering for sensitive tables ────────────────────────────
        # Managers may see WHO the employees are but never their salary figures —
        # only Admin sees salary data. This blocks salary harvesting via the API.
        if table == "hr_employees" and user_role == "Manager":
            data = [
                {k: v for k, v in row.items()
                 if k not in ("salary", "base_salary", "hashed_password")}
                for row in data
            ]
        # hashed_password must NEVER leave the server, even for Admin reading users.
        if table == "users":
            data = [{k: v for k, v in row.items() if k != "hashed_password"} for row in data]

        return _ok(data)

    except Exception as exc:
        logger.exception("get_data failed for table: %s", table)
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# POST /api/auth/login (mock - FYP demo)
# ============================================================================

@app.post("/api/auth/login")
async def login(body: LoginRequest):
    """Authenticate user against the users table."""
    with get_session() as session:
        stmt = select(User).where(User.email == body.email)
        user = session.exec(stmt).first()

        if user is None or not verify_password(body.password, user.hashed_password):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        if not user.is_approved:
            raise HTTPException(status_code=403, detail="Your account is pending admin approval.")

        # Use the role column directly — set at signup or by admin assignment.
        # NOTE: role is baked into the (stateless) JWT, so an admin's role change
        # for a user takes effect on that user's NEXT login, not immediately.
        role = user.role  # "Admin" | "Manager" | "Cashier" | "Accountant"
        access_token = create_access_token({
            "sub": str(user.id),
            "role": role,
            "name": user.name,
            "department": user.department,
        })

        return _ok({
            "access_token": access_token,
            "token_type": "bearer",
            "id": user.id,
            "user_id": user.id,
            "name": user.name,
            "email": user.email,
            "department": user.department,
            "role": role,
            "is_approved": user.is_approved,
            "avatar": None,
        })


# ============================================================================
# POST /api/signup
# ============================================================================

@app.post("/api/signup")
async def signup(body: UserCreate):
    """Register a new user. First user auto-becomes Admin; others need approval."""
    with get_session() as session:
        # Check for duplicate email
        existing = session.exec(select(User).where(User.email == body.email)).first()
        if existing:
            raise HTTPException(status_code=400, detail="Email already registered.")

        # Count existing users to determine admin auto-assign
        user_count = session.exec(select(func.count()).select_from(User)).one()

        if user_count == 0:
            # First user becomes Admin, auto-approved
            department = "Admin"
            role = "Admin"
            is_approved = True
            msg = "Admin account created successfully."
        else:
            department = body.department if body.department and body.department != "Pending" else "Pending"
            # Default to Cashier (least privilege) if an invalid/missing role is requested.
            # "Admin" can never be self-assigned at signup.
            role = body.role if body.role in ("Manager", "Cashier", "Accountant") else "Cashier"
            is_approved = False
            msg = "Account created successfully. Please wait for Admin approval."

        new_user = User(
            name=body.name,
            contact_number=body.contact_number,
            email=body.email,
            hashed_password=get_password_hash(body.password),
            department=department,
            role=role,
            is_approved=is_approved,
        )
        session.add(new_user)
        session.commit()
        session.refresh(new_user)

        return _ok({
            "id": new_user.id,
            "name": new_user.name,
            "email": new_user.email,
            "department": new_user.department,
            "role": new_user.role,
            "is_approved": new_user.is_approved,
            "message": msg,
        })


# ============================================================================
# GET /api/admin/pending-users  (Admin only)
# ============================================================================

@app.get("/api/admin/pending-users")
async def get_pending_users(current_user: dict = Depends(require_admin)):
    """List all users awaiting admin approval."""
    with get_session() as session:
        stmt = select(User).where(User.is_approved == False).order_by(col(User.created_at).desc())  # type: ignore[arg-type]
        users = session.exec(stmt).all()
        return _ok([
            {
                "id": u.id,
                "name": u.name,
                "email": u.email,
                "department": u.department,
                "role": u.role,  # requested role — admin can override at approval
                "contact_number": u.contact_number,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in users
        ])


# ============================================================================
# POST /api/admin/approve-user/{user_id}
# ============================================================================

@app.post("/api/admin/approve-user/{user_id}")
async def approve_user(user_id: int, current_user: dict = Depends(require_admin)):
    """Approve a pending user account."""
    with get_session() as session:
        user = session.get(User, user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found.")
        user.is_approved = True
        audit_service.write_audit(
            action=audit_service.AuditAction.USER_APPROVED, module="auth", target_table="users",
            target_id=user_id,
            description=f"User approved: '{user.name}' ({user.email}) approved by '{current_user.get('name')}'",
            after_state={"user_id": user_id, "name": user.name, "email": user.email, "approved_by": current_user.get("name")},
            session=session,
        )
        session.commit()
        return _ok({"message": f"User '{user.name}' has been approved."})


# ============================================================================
# PATCH /api/admin/users/{user_id}/role  (Admin only)
# ============================================================================

class RoleUpdateBody(BaseModel):
    role: str


@app.patch("/api/admin/users/{user_id}/role")
async def update_user_role(user_id: int, body: RoleUpdateBody, current_user: dict = Depends(require_admin)):
    """Change a user's RBAC role. Admin only. Takes effect on the user's next login
    (role is baked into the stateless JWT)."""
    new_role = (body.role or "").strip()
    if new_role not in ("Admin", "Manager", "Cashier", "Accountant"):
        raise HTTPException(status_code=422, detail="Invalid role.")

    if user_id == int(current_user["sub"]):
        raise HTTPException(status_code=400, detail="You cannot change your own role.")

    with get_session() as session:
        user = session.get(User, user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found.")
        old_role = user.role
        user.role = new_role
        audit_service.write_audit(
            action="USER_ROLE_CHANGED", module="auth", target_table="users",
            target_id=user_id,
            description=f"Role changed for '{user.name}': {old_role} → {new_role} by '{current_user.get('name')}'",
            before_state={"user_id": user_id, "role": old_role},
            after_state={"user_id": user_id, "role": new_role, "changed_by": current_user.get("name")},
            session=session,
        )
        session.commit()
        session.refresh(user)
        return _ok({
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "department": user.department,
            "role": user.role,
            "is_approved": user.is_approved,
        })


# ============================================================================
# GET /api/audit-log  — immutable audit trail (Admin only, read-only)
# ============================================================================

@app.get("/api/audit-log")
async def get_audit_log(
    module:     str = "",
    action:     str = "",
    user_id:    int = 0,
    date_range: str = "this_week",
    limit:      int = 100,
    current_user: dict = Depends(require_admin),
):
    """Return audit log entries (newest first). Admin only. Read-only — there is
    no update or delete route for audit_log by design (append-only)."""
    from datetime import timedelta
    now = local_now()
    # Resolve date_range → inclusive lower bound (None = no lower bound).
    if date_range == "today":
        cutoff = datetime(now.year, now.month, now.day)
    elif date_range == "yesterday":
        cutoff = datetime(now.year, now.month, now.day) - timedelta(days=1)
    elif date_range in ("this_week", "current_week"):
        cutoff = datetime(now.year, now.month, now.day) - timedelta(days=now.weekday())
    elif date_range in ("this_month", "current_month"):
        cutoff = datetime(now.year, now.month, 1)
    else:  # "all" or unrecognized → no lower bound
        cutoff = None

    with get_session() as session:
        query = select(AuditLog).order_by(col(AuditLog.created_at).desc())
        if module:
            query = query.where(AuditLog.module == module)
        if action:
            query = query.where(AuditLog.action == action)
        if user_id:
            query = query.where(AuditLog.user_id == user_id)
        if cutoff is not None:
            query = query.where(AuditLog.created_at >= cutoff)
        query = query.limit(max(1, min(int(limit or 100), 500)))
        rows = session.exec(query).all()
        return _ok([_serialize_row(r.dict()) for r in rows])


# ============================================================================
# GET /api/dashboard-stats  (Fix 5: Live dashboard data)
# ============================================================================

@app.get("/api/dashboard-stats")
async def dashboard_stats(current_user: dict = Depends(require_any_staff)):
    """Aggregated stats for the React dashboard — all from live DB."""
    from datetime import timedelta
    try:
        today = local_now().date()
        month_start = today.replace(day=1)
        week_ago = today - timedelta(days=6)

        with engine.connect() as conn:
            # KPI: total inventory items
            inv_count = conn.execute(text("SELECT COUNT(*) FROM inventory_items")).scalar() or 0

            # KPI: sales today
            sales_today = conn.execute(
                text("SELECT COUNT(*) FROM sale_records WHERE sale_date::date = :d"),
                {"d": today},
            ).scalar() or 0

            # KPI: revenue this month
            revenue_mtd = conn.execute(
                text("SELECT COALESCE(SUM(amount),0) FROM finance_entries WHERE entry_type='REVENUE' AND entry_date >= :ms"),
                {"ms": month_start},
            ).scalar() or 0

            # KPI: active employees
            emp_count = conn.execute(text("SELECT COUNT(*) FROM hr_employees")).scalar() or 0

            # Sales trend (last 7 days)
            sales_trend_rows = conn.execute(
                text(
                    "SELECT sale_date::date AS d, COALESCE(SUM(sale_price),0) AS total, COUNT(*) AS orders "
                    "FROM sale_records WHERE sale_date::date >= :wa "
                    "GROUP BY sale_date::date ORDER BY d"
                ),
                {"wa": week_ago},
            ).fetchall()
            sales_trend = [
                {"date": r[0].strftime("%b %d"), "sales": float(r[1]), "orders": int(r[2])}
                for r in sales_trend_rows
            ]

            # Top 8 inventory by quantity
            inv_rows = conn.execute(
                text("SELECT item_name, quantity, unit_cost FROM inventory_items ORDER BY quantity DESC LIMIT 8")
            ).fetchall()
            top_inventory = [
                {"name": r[0][:18], "quantity": int(r[1] or 0), "cost": float(r[2] or 0)}
                for r in inv_rows
            ]

            # Expense breakdown by description keyword
            expense_rows = conn.execute(
                text(
                    "SELECT description, COALESCE(SUM(amount),0) AS total "
                    "FROM finance_entries WHERE entry_type='EXPENSE' "
                    "GROUP BY description ORDER BY total DESC LIMIT 6"
                )
            ).fetchall()
            colors = ["#3b82f6", "#8b5cf6", "#f59e0b", "#10b981", "#ef4444", "#ec4899"]
            expense_cats = [
                {"name": r[0][:20] if r[0] else "Other", "value": float(r[1]), "color": colors[i % len(colors)]}
                for i, r in enumerate(expense_rows)
            ]

            # Recent activity (last 10 records across tables)
            activities = []
            recent_sales = conn.execute(
                text("SELECT sale_id, sale_price, sale_date FROM sale_records ORDER BY sale_id DESC LIMIT 5")
            ).fetchall()
            for r in recent_sales:
                activities.append({
                    "id": f"s-{r[0]}", "type": "sale",
                    "description": f"Sale recorded: Rp {r[1]:,.0f}" if r[1] else "Sale recorded",
                    "timestamp": r[2].isoformat() if r[2] else "", "status": "success",
                })

            recent_finance = conn.execute(
                text("SELECT entry_id, entry_type, amount, description, entry_date FROM finance_entries ORDER BY entry_id DESC LIMIT 5")
            ).fetchall()
            for r in recent_finance:
                activities.append({
                    "id": f"f-{r[0]}", "type": "finance",
                    "description": f"{r[1]}: Rp {r[2]:,.0f} - {r[3] or ''}"[:60],
                    "timestamp": r[4].isoformat() if r[4] else "", "status": "success" if r[1] == "REVENUE" else "warning",
                })

            activities.sort(key=lambda a: a["timestamp"], reverse=True)

        role = current_user.get("role", "Cashier")
        full = {
            "kpis": {
                "inventory_count": inv_count,
                "sales_today": sales_today,
                "revenue_mtd": float(revenue_mtd),
                "employee_count": emp_count,
            },
            "sales_trend": sales_trend,
            "top_inventory": top_inventory,
            "expense_categories": expense_cats,
            "activities": activities[:10],
        }

        # ── Role-aware dashboard scoping ─────────────────────────────────────
        if role == "Cashier":
            # Only operational KPIs — no revenue/expense/payroll/finance analytics.
            return _ok({
                "kpis": {"inventory_count": inv_count, "sales_today": sales_today},
                "top_inventory": top_inventory,
                "sales_trend": [],
                "expense_categories": [],
                "activities": [a for a in activities if a.get("type") != "finance"][:10],
            })
        if role == "Accountant":
            # Full finance view, but no HR payroll / employee headcount.
            kpis = {k: v for k, v in full["kpis"].items() if k != "employee_count"}
            return _ok({**full, "kpis": kpis})
        # Admin and Manager get the full dashboard.
        return _ok(full)

    except Exception as exc:
        logger.exception("dashboard-stats failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# Track D — Executive Reporting & Productivity
# Auth: require_finance (Admin, Manager, Accountant — NOT Cashier).
# ============================================================================

@app.get("/api/executive/kpis")
async def executive_kpis(range: str = "week", current_user: dict = Depends(require_finance)):
    """Cross-module KPI bundle. range: today | week | month | last_month."""
    try:
        return _ok(executive_service.get_all_kpis(range_key=range))
    except Exception as exc:
        logger.exception("executive_kpis failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/executive/kpis/trend")
async def executive_trend(range: str = "week", current_user: dict = Depends(require_finance)):
    """Per-day labor-efficiency series for the chart. [] when no production data."""
    try:
        start, end = executive_service._resolve_date_range(range)
        return _ok({"trend": executive_service.get_labor_efficiency_trend(start, end)})
    except Exception as exc:
        logger.exception("executive_trend failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/executive/summary")
async def get_executive_summary(range: str = "week", current_user: dict = Depends(require_finance)):
    """Cached AI summary if < 6h old, else regenerate. range applies on regeneration."""
    try:
        with get_session() as db_session:
            cached = executive_service.get_cached_summary(db_session)
            if cached:
                return _ok(cached)
            kpis = executive_service.get_all_kpis(range_key=range)
            summary = generate_executive_summary(kpis)
            executive_service.cache_summary(summary, kpis, db_session)
            return _ok({"summary": summary, "cached_at": local_now().isoformat(), "from_cache": False})
    except Exception as exc:
        logger.exception("get_executive_summary failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/executive/summary/regenerate")
async def regenerate_executive_summary(range: str = "week", current_user: dict = Depends(require_admin)):
    """Force a fresh summary regardless of cache age. Admin only."""
    try:
        kpis = executive_service.get_all_kpis(range_key=range)
        summary = generate_executive_summary(kpis)
        with get_session() as db_session:
            executive_service.cache_summary(summary, kpis, db_session)
        return _ok({
            "summary": summary, "cached_at": local_now().isoformat(),
            "from_cache": False, "regenerated": True,
        })
    except Exception as exc:
        logger.exception("regenerate_executive_summary failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# GET /api/hr/employee/{employee_id}
# ============================================================================

@app.get("/api/hr/employee/{employee_id}")
async def get_employee_by_id(employee_id: int, current_user: dict = Depends(require_any_staff)):
    """Fetch a single HR employee by primary key.

    Admin/Manager may view any record. Cashier/Accountant may only view their
    OWN record (there is no users↔hr_employees FK, so we match the token name).
    """
    with get_session() as session:
        employee = session.exec(
            select(HREmployee).where(HREmployee.employee_id == employee_id)
        ).first()
        if not employee:
            raise HTTPException(status_code=404, detail=f"No employee found with id={employee_id}")

        if user_has_role(current_user, "Cashier", "Accountant"):
            token_name = (current_user.get("name") or "").strip().lower()
            if (employee.full_name or "").strip().lower() != token_name:
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED)

        data = employee.dict()
        # Non-admins never see salary figures through this endpoint.
        if not user_has_role(current_user, "Admin"):
            data.pop("salary", None)
            data.pop("base_salary", None)
        return _ok(data)


# ============================================================================
# PATCH /api/hr/employee/{employee_id}
# ============================================================================

@app.patch("/api/hr/employee/{employee_id}")
async def update_employee_by_id(employee_id: int, updates: dict = Body(...), current_user: dict = Depends(require_admin)):
    """Update specific fields of an HR employee."""
    with get_session() as session:
        employee = session.exec(
            select(HREmployee).where(HREmployee.employee_id == employee_id)
        ).first()
        if not employee:
            raise HTTPException(status_code=404, detail=f"No employee found with id={employee_id}")
        for field, value in updates.items():
            if hasattr(employee, field) and field != "employee_id":
                setattr(employee, field, value)
        session.add(employee)
        session.commit()
        session.refresh(employee)
        return _ok({"success": True, "updated": employee.dict()})


# ============================================================================
# GET /api/hr/attendance  (Attendance for a date)
# ============================================================================

class AttendanceMarkRequest(BaseModel):
    date: str  # YYYY-MM-DD
    records: list[dict]  # [{employee_id: int, status: str}]


@app.get("/api/hr/attendance")
async def get_attendance(date: str = "", current_user: dict = Depends(require_hr_read)):
    """Fetch attendance for a given date.

    Starts from hr_employees so ALL active employees always appear — even those
    who have not clocked in yet or are on approved leave.
    Employees on approved leave show status 'On Leave'; unrecorded employees
    show status None (not marked).
    """
    from datetime import date as date_type
    from sqlalchemy import text as sa_text
    try:
        if date and date.strip():
            target_date = date_type.fromisoformat(date.strip()[:10])
        else:
            target_date = local_now().date()

        sql = sa_text("""
            SELECT
                e.employee_id,
                e.full_name,
                e.department,
                CAST(:target_date AS DATE)                         AS date,
                COALESCE(
                    a.status,
                    CASE WHEN lr.id IS NOT NULL THEN 'On Leave' ELSE NULL END
                )                                                  AS status,
                (a.id IS NOT NULL OR lr.id IS NOT NULL)            AS is_marked
            FROM hr_employees e
            LEFT JOIN attendance_logs a
                   ON e.employee_id = a.employee_id
                  AND a.date = CAST(:target_date AS DATE)
            LEFT JOIN leave_requests lr
                   ON e.employee_id = lr.employee_id
                  AND CAST(:target_date AS DATE) BETWEEN lr.start_date AND lr.end_date
                  AND UPPER(lr.status) = 'APPROVED'
            WHERE e.is_active = TRUE
            ORDER BY e.full_name
        """)

        with engine.connect() as conn:
            rows = conn.execute(sql, {"target_date": target_date.isoformat()}).fetchall()

        result = [
            {
                "employee_id": r[0],
                "full_name":   r[1],
                "department":  r[2],
                "date":        r[3].isoformat() if hasattr(r[3], "isoformat") else str(r[3]),
                "status":      r[4],
                "is_marked":   bool(r[5]),
            }
            for r in rows
        ]

        return _ok({
            "date":      target_date.isoformat(),
            "employees": result,
            "total":     len(result),
            "marked":    sum(1 for r in result if r["is_marked"]),
        })

    except Exception as exc:
        logger.exception("get_attendance failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/hr/attendance/mark")
async def mark_attendance(body: AttendanceMarkRequest, current_user: dict = Depends(require_manager)):
    """Bulk mark attendance for employees on a given date.

    Upserts: if a record already exists for (employee_id, date), updates it;
    otherwise inserts a new one.
    """
    from datetime import date as date_type
    try:
        target_date = date_type.fromisoformat(body.date.strip()[:10])

        with get_session() as session:
            updated = 0
            inserted = 0

            for rec in body.records:
                emp_id = int(rec.get("employee_id", 0))
                status = str(rec.get("status", "Present")).strip()
                if emp_id <= 0 or status not in ("Present", "Absent", "Leave"):
                    continue

                # Check if record exists
                existing = session.exec(
                    select(AttendanceLog)
                    .where(AttendanceLog.employee_id == emp_id)
                    .where(AttendanceLog.date == target_date)
                ).first()

                if existing:
                    existing.status = status
                    session.add(existing)
                    updated += 1
                else:
                    new_log = AttendanceLog(
                        employee_id=emp_id,
                        date=target_date,
                        status=status,
                    )
                    session.add(new_log)
                    inserted += 1

            session.commit()

        return _ok({
            "message": f"Attendance saved for {body.date}: {inserted} new, {updated} updated.",
            "inserted": inserted,
            "updated": updated,
        })

    except Exception as exc:
        logger.exception("mark_attendance failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# Health check
# ============================================================================

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "SmartBiz AI API"}


@app.get("/api/units")
async def get_units():
    """Return the canonical list of units of measure.

    Used by frontend dropdowns across Inventory, Raw Materials, BOM, Sales.
    No auth required — the unit list is not sensitive data and forms need it
    on load.
    """
    return {
        "units": VALID_UNITS,
        "labels": UNIT_LABELS,
        "groups": UNIT_GROUPS,
        "default": DEFAULT_UNIT,
    }

# ============================================================================
# GET /api/customers  (CRM)
# ============================================================================

@app.get("/api/customers")
def get_all_customers(current_user: dict = Depends(require_sales)):
    """Return all customers ordered by name for the HITL sales dropdown."""
    with get_session() as db_session:
        customers = db_session.exec(
            select(Customer).order_by(Customer.full_name)
        ).all()
        result = [c.dict() for c in customers]
    return _ok(result)


@app.post("/api/customers")
def create_customer(body: dict = Body(...), current_user: dict = Depends(require_sales)):
    """Create a customer (manually or during a sale)."""
    if not (body or {}).get("full_name", "").strip():
        raise HTTPException(status_code=400, detail="Customer name is required.")
    with get_session() as db_session:
        customer = Customer(
            full_name=body["full_name"].strip(),
            email=body.get("email") or None,
            phone=body.get("phone") or None,
            address=body.get("address") or None,
            company_name=body.get("company_name") or None,
            notes=body.get("notes") or None,
        )
        db_session.add(customer)
        db_session.commit()
        db_session.refresh(customer)
        result = customer.dict()
    return _ok(result)


@app.patch("/api/customers/{customer_id}")
def update_customer(customer_id: int, body: dict = Body(...), current_user: dict = Depends(require_sales)):
    """Update a customer's fields."""
    with get_session() as db_session:
        customer = db_session.get(Customer, customer_id)
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found.")
        for field in ("full_name", "email", "phone", "address", "company_name", "notes"):
            if field in body:
                setattr(customer, field, body[field])
        db_session.add(customer)
        db_session.commit()
        db_session.refresh(customer)
        result = customer.dict()
    return _ok(result)


@app.delete("/api/customers/{customer_id}")
def delete_customer(customer_id: int, current_user: dict = Depends(require_admin)):
    """Delete a customer. Admin only."""
    with get_session() as db_session:
        customer = db_session.get(Customer, customer_id)
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found.")
        db_session.delete(customer)
        db_session.commit()
    return _ok({"deleted": True, "customer_id": customer_id})


@app.post("/api/hr/employee")
def create_employee(body: dict = Body(...), current_user: dict = Depends(require_admin)):
    """Create an employee record manually. Admin only."""
    if not (body or {}).get("full_name", "").strip():
        raise HTTPException(status_code=400, detail="Employee full name is required.")
    with get_session() as db_session:
        employee = HREmployee(
            full_name=body["full_name"].strip(),
            department=body.get("department") or None,
            salary=float(body.get("salary") or 0.0),
            base_salary=float(body.get("base_salary") or body.get("salary") or 0.0),
            email=body.get("email") or None,
            phone=body.get("phone") or None,
            address=body.get("address") or None,
            employee_code=body.get("employee_code") or None,
            is_active=True,
        )
        db_session.add(employee)
        db_session.commit()
        db_session.refresh(employee)
        result = employee.dict()
    return _ok(result)


# ============================================================================
# GET /api/invoices/{filename}  (PDF invoice download)
# ============================================================================

@app.get("/api/invoices/{filename}")
def download_invoice(filename: str, current_user: dict = Depends(require_sales)):
    """Serve a generated PDF invoice. Sanitises filename to block path traversal."""
    safe_name = os.path.basename(filename)  # security: strip any path components
    filepath  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "invoices", safe_name)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail=f"Invoice '{safe_name}' not found.")
    return FileResponse(
        path=filepath,
        filename=safe_name,
        media_type="application/pdf",
    )


# ============================================================================
# GET /api/reports/top-products  (Top selling products by revenue)
# ============================================================================

@app.get("/api/reports/top-products")
def top_products_endpoint(limit: int = 10, current_user: dict = Depends(require_finance)):
    """
    Returns top N products by revenue with their percentage of grand total.
    Uses raw SQL via engine.connect() for maximum SQLModel/SQLAlchemy compatibility.
    Never returns HTTP 500 — errors are captured in debug_error field.
    Query param: limit (default 10, max 20).
    """
    import traceback
    try:
        limit = min(max(int(limit), 1), 20)
        sql = text("""
            WITH ranked AS (
                SELECT
                    item_name,
                    SUM(COALESCE(NULLIF(grand_total, 0), unit_price * quantity_sold, 0.0)) AS total_revenue,
                    SUM(quantity_sold) AS total_qty
                FROM sale_records
                WHERE item_name IS NOT NULL AND item_name != ''
                GROUP BY item_name
            ),
            totals AS (
                SELECT COALESCE(SUM(total_revenue), 0.0) AS grand_total FROM ranked
            )
            SELECT
                r.item_name,
                r.total_revenue,
                r.total_qty,
                CASE WHEN t.grand_total > 0
                     THEN r.total_revenue * 100.0 / t.grand_total
                     ELSE 0.0
                END AS percentage
            FROM ranked r, totals t
            ORDER BY r.total_revenue DESC
            LIMIT :limit
        """)
        with engine.connect() as conn:
            rows = conn.execute(sql, {"limit": limit}).fetchall()
        if not rows:
            return {"products": [], "total_items": 0}
        products = [
            {
                "item_name":     row[0],
                "total_revenue": round(float(row[1] or 0), 2),
                "total_qty":     int(row[2] or 0),
                "percentage":    round(float(row[3] or 0), 1),
            }
            for row in rows
        ]
        return {"products": products, "total_items": len(products)}
    except Exception as e:
        traceback.print_exc()
        return {"products": [], "total_items": 0, "debug_error": str(e)}


# ============================================================================
# GET /api/reports/{filename}  (PDF report download)
# ============================================================================

@app.get("/api/reports/{filename}")
def download_report(filename: str, current_user: dict = Depends(require_finance)):
    """Serve a generated PDF report. Sanitises filename to block path traversal."""
    safe_name = os.path.basename(filename)  # security: strip any path components
    filepath  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", safe_name)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail=f"Report '{safe_name}' not found.")
    return FileResponse(
        path=filepath,
        filename=safe_name,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={safe_name}"},
    )


# ============================================================================
# POST /api/reports/generate  (structured table → PDF)
# ============================================================================

class ReportGenerateRequest(BaseModel):
    title: str
    columns: list[str]
    rows: list[list]
    summary_lines: list[str] = []


@app.post("/api/reports/generate")
def generate_report(body: ReportGenerateRequest, current_user: dict = Depends(require_finance)):
    """Accept structured table data and return a PDF download URL."""
    from report_pdf_service import generate_report_pdf
    filename = generate_report_pdf(
        title=body.title,
        columns=body.columns,
        rows=body.rows,
        summary_lines=body.summary_lines,
    )
    if not filename:
        raise HTTPException(status_code=500, detail="PDF generation failed.")
    return {"pdf_url": f"/api/reports/{filename}"}


# ============================================================================
# Request body models — Admin / User settings
# ============================================================================

class ProfileUpdateBody(BaseModel):
    user_id: int
    name: str = ""
    email: str = ""


class PasswordChangeBody(BaseModel):
    user_id: int
    current_password: str
    new_password: str


# ============================================================================
# GET /api/admin/approved-leaves
# ============================================================================

@app.get("/api/admin/approved-leaves")
async def approved_leaves(current_user: dict = Depends(require_hr_read)):
    """Return employees currently on approved leave (overlapping today)."""
    with get_session() as db_session:
        return _ok(get_approved_leaves(db_session))


# ============================================================================
# PUT /api/users/update-profile
# ============================================================================

@app.put("/api/users/update-profile")
async def update_profile(body: ProfileUpdateBody, current_user: dict = Depends(require_any_staff)):
    """Update the authenticated user's display name and email."""
    with get_session() as db_session:
        return _ok(
            update_user_profile(
                user_id=body.user_id,
                name=body.name,
                email=body.email,
                db_session=db_session,
            )
        )


# ============================================================================
# PUT /api/users/change-password
# ============================================================================

@app.put("/api/users/change-password")
async def change_password(body: PasswordChangeBody, current_user: dict = Depends(require_any_staff)):
    """Verify the current password then hash and save the new one."""
    with get_session() as db_session:
        return _ok(
            change_user_password(
                user_id=body.user_id,
                current_password=body.current_password,
                new_password=body.new_password,
                db_session=db_session,
            )
        )


# ============================================================================
# Production & Manufacturing  (Track B)
# ============================================================================

class ProductionBatchCreate(BaseModel):
    product_sku: str
    quantity_to_produce: int
    assigned_to_id: int | None = None
    deadline: str | None = None  # ISO date "YYYY-MM-DD"
    notes: str | None = None
    # Optional per-batch cost override (saved as a batch-level ProductCostConfig row).
    cost_override: dict | None = None


class BatchStatusUpdate(BaseModel):
    status: str


class BOMItemCreate(BaseModel):
    finished_product_sku: str
    raw_material_sku: str
    quantity_per_unit: float
    unit_of_measure: str | None = None


@app.get("/api/production/kpis")
def production_kpis(current_user: dict = Depends(require_manager)):
    """Header KPIs for the Production page."""
    return production_service.get_production_kpis()


@app.get("/api/production/batches")
def production_batches(status: str = "", current_user: dict = Depends(require_manager)):
    """List production batches, optionally filtered by status."""
    return production_service.get_all_batches(status_filter=status or None)


@app.get("/api/production/batches/{batch_id}")
def production_batch_detail(batch_id: int, current_user: dict = Depends(require_manager)):
    """Fetch a single production batch by id."""
    return production_service.get_batch_by_id(batch_id)


@app.post("/api/production/batches")
def production_batch_create(body: ProductionBatchCreate, current_user: dict = Depends(require_manager)):
    """Create a new production batch. created_by comes from the JWT."""
    deadline = None
    if body.deadline:
        try:
            deadline = date.fromisoformat(body.deadline.strip()[:10])
        except ValueError:
            raise HTTPException(status_code=422, detail="deadline must be an ISO date (YYYY-MM-DD).")
    return production_service.create_batch(
        product_sku=body.product_sku,
        quantity_to_produce=body.quantity_to_produce,
        assigned_to_id=body.assigned_to_id,
        deadline=deadline,
        notes=body.notes,
        created_by_id=int(current_user["sub"]),
        cost_override=body.cost_override,
    )


@app.patch("/api/production/batches/{batch_id}/status")
def production_batch_status(batch_id: int, body: BatchStatusUpdate, current_user: dict = Depends(require_manager)):
    """Advance a batch's status. FINISHED triggers the inventory automation. Admin only."""
    new_status = (body.status or "").strip().upper()
    if new_status not in ("ASSEMBLING", "QC", "FINISHED"):
        raise HTTPException(
            status_code=422,
            detail="status must be one of ASSEMBLING, QC, FINISHED.",
        )
    return production_service.update_batch_status(batch_id, new_status)


@app.get("/api/production/bom")
def production_bom(product_sku: str = "", current_user: dict = Depends(require_manager)):
    """List BOM rules — for one product if product_sku given, else all grouped by product."""
    if product_sku.strip():
        return production_service.get_bom_items(product_sku.strip())
    return production_service.get_all_bom_items()


@app.post("/api/production/bom")
def production_bom_create(body: BOMItemCreate, current_user: dict = Depends(require_admin)):
    """Create a BOM rule. Admin only."""
    return production_service.create_bom_item(
        finished_product_sku=body.finished_product_sku,
        raw_material_sku=body.raw_material_sku,
        quantity_per_unit=body.quantity_per_unit,
        unit_of_measure=body.unit_of_measure,
    )


@app.delete("/api/production/bom/{bom_id}")
def production_bom_delete(bom_id: int, current_user: dict = Depends(require_admin)):
    """Delete a BOM rule (blocked if an active batch uses its product). Admin only."""
    return production_service.delete_bom_item(bom_id)


# ============================================================================
# Product costing + profit tracking
# ============================================================================

def _universal_cfg_dict(cfg: UniversalCostConfig) -> dict:
    return {
        "config_id": cfg.config_id,
        "direct_labor_per_unit": cfg.direct_labor_per_unit,
        "moh_per_unit": cfg.moh_per_unit,
        "sga_per_unit": cfg.sga_per_unit,
        "logistics_per_unit": cfg.logistics_per_unit,
        "target_margin_pct": cfg.target_margin_pct,
        "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
        "updated_by_name": cfg.updated_by_name,
    }


# NOTE: these universal routes MUST be declared BEFORE /cost-config/{product_sku},
# otherwise "universal" is captured as a product_sku path param.
@app.get("/api/production/cost-config/universal")
def get_universal_cost_config(current_user: dict = Depends(require_any_staff)):
    """Get the global default cost config (single row)."""
    with get_session() as session:
        cfg = session.exec(
            select(UniversalCostConfig).where(UniversalCostConfig.config_id == 1)
        ).first()
        if not cfg:
            return _ok({
                "config_id": 1, "direct_labor_per_unit": 0.0, "moh_per_unit": 0.0,
                "sga_per_unit": 0.0, "logistics_per_unit": 0.0, "target_margin_pct": 30.0,
                "updated_at": None, "updated_by_name": None,
            })
        return _ok(_universal_cfg_dict(cfg))


@app.put("/api/production/cost-config/universal")
def update_universal_cost_config(body: dict = Body(...), current_user: dict = Depends(require_admin)):
    """Update the global default cost config. Admin only."""
    with get_session() as session:
        cfg = session.exec(
            select(UniversalCostConfig).where(UniversalCostConfig.config_id == 1)
        ).first()
        if not cfg:
            cfg = UniversalCostConfig(config_id=1)
        for field in ("direct_labor_per_unit", "moh_per_unit", "sga_per_unit",
                      "logistics_per_unit", "target_margin_pct"):
            if field in body and body[field] is not None:
                try:
                    setattr(cfg, field, float(body[field]))
                except (TypeError, ValueError):
                    raise HTTPException(status_code=422, detail=f"{field} must be a number")
        cfg.updated_at = local_now()
        cfg.updated_by_name = current_user.get("name")
        session.add(cfg)
        session.commit()
        session.refresh(cfg)
        return _ok(_universal_cfg_dict(cfg))


@app.get("/api/production/cost-config/{product_sku}")
def get_cost_config(product_sku: str, current_user: dict = Depends(require_manager)):
    """Fetch the cost config for a product (creating a default one if none exists)."""
    with get_session() as session:
        # Product-name fallback: the finished-goods inventory name, else the SKU.
        inv = session.exec(
            select(InventoryItem).where(InventoryItem.sku == product_sku)
        ).first()
        name = inv.item_name if inv else product_sku
        config = cost_service.get_or_create_cost_config(product_sku, name, session)
        session.commit()
        session.refresh(config)
        return config.dict()


@app.post("/api/production/cost-config")
@app.put("/api/production/cost-config/{product_sku}")
def upsert_cost_config(body: dict = Body(...), product_sku: str | None = None,
                       current_user: dict = Depends(require_admin)):
    """Create or update a product's cost config. Admin only.

    Body: product_sku, product_name, direct_labor_per_unit, moh_per_unit,
    sga_per_unit, logistics_per_unit, target_margin_pct, fixed_selling_price.
    """
    data = dict(body or {})
    if product_sku and not data.get("product_sku"):
        data["product_sku"] = product_sku  # PUT path — SKU from the URL
    try:
        with get_session() as session:
            config = cost_service.upsert_cost_config(data, session)
            session.commit()
            session.refresh(config)
            return config.dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/production/batch/{batch_id}/cost")
def get_batch_cost(batch_id: int, current_user: dict = Depends(require_manager)):
    """Return the immutable cost breakdown recorded when a batch was FINISHED."""
    with get_session() as session:
        row = session.exec(
            select(BatchCostBreakdown)
            .where(BatchCostBreakdown.batch_id == batch_id)
            .order_by(BatchCostBreakdown.created_at.desc())  # type: ignore[union-attr]
        ).first()
        if not row:
            raise HTTPException(
                status_code=404,
                detail=f"No cost breakdown found for batch #{batch_id}. "
                       "It is created when the batch is marked FINISHED.",
            )
        return row.dict()


@app.get("/api/finance/profit-report")
def get_profit_report(date_from: str | None = None, date_to: str | None = None,
                      current_user: dict = Depends(require_finance)):
    """Sales with cost + profit over an optional date range (ISO YYYY-MM-DD)."""
    with get_session() as session:
        stmt = select(SaleRecord)
        if date_from:
            try:
                stmt = stmt.where(SaleRecord.sale_date >= datetime.fromisoformat(date_from))
            except ValueError:
                raise HTTPException(status_code=422, detail="date_from must be ISO YYYY-MM-DD")
        if date_to:
            try:
                # inclusive end-of-day
                end = datetime.fromisoformat(date_to)
                end = end.replace(hour=23, minute=59, second=59)
                stmt = stmt.where(SaleRecord.sale_date <= end)
            except ValueError:
                raise HTTPException(status_code=422, detail="date_to must be ISO YYYY-MM-DD")
        stmt = stmt.order_by(SaleRecord.sale_date.desc())  # type: ignore[union-attr]
        sales = session.exec(stmt).all()

        rows = []
        total_revenue = total_cost = total_profit = 0.0
        for s in sales:
            revenue = float(s.grand_total if s.grand_total is not None else (s.sale_price or 0.0))
            cost = float(s.cost_price or 0.0) * int(s.quantity_sold or 0)
            profit = float(s.profit_amount) if s.profit_amount is not None else round(revenue - cost, 2)
            total_revenue += revenue
            total_cost += cost
            total_profit += profit
            rows.append({
                "sale_id": s.sale_id,
                "item_name": s.item_name,
                "customer_name": s.customer_name,
                "quantity_sold": s.quantity_sold,
                "unit_of_measure": getattr(s, "unit_of_measure", "pcs"),
                "revenue": round(revenue, 2),
                "cost_price": round(float(s.cost_price or 0.0), 2),
                "profit_amount": round(profit, 2),
                "sale_date": s.sale_date.isoformat() if s.sale_date else None,
            })
        return {
            "rows": rows,
            "totals": {
                "revenue": round(total_revenue, 2),
                "cost": round(total_cost, 2),
                "profit": round(total_profit, 2),
                "count": len(rows),
            },
        }


# ============================================================================
# Supply Chain Management (vendors + purchase orders + auto-reorder)
# ============================================================================

class VendorCreate(BaseModel):
    name: str
    contact_email: str | None = None
    contact_phone: str | None = None
    lead_time_days: int = 7
    address: str | None = None
    notes: str | None = None
    contact_person: str | None = None
    category: str | None = None
    email_enabled: bool = False
    is_default: bool = False


class PurchaseOrderCreate(BaseModel):
    item_name: str
    quantity: int
    unit_cost: float
    vendor_id: int | None = None
    sku: str | None = None
    target_table: str = "inventory_items"  # inventory_items | raw_materials
    expected_date: str | None = None       # ISO date "YYYY-MM-DD"
    notes: str | None = None


class POStatusUpdate(BaseModel):
    status: str


@app.get("/api/scm/kpis")
def scm_kpis(current_user: dict = Depends(require_manager)):
    """Header KPIs for the Supply Chain page."""
    return _ok(scm_service.get_scm_kpis())


@app.get("/api/scm/vendors")
def scm_vendors(active_only: bool = False, current_user: dict = Depends(require_manager)):
    """List vendors, optionally only active ones."""
    return _ok(scm_service.get_all_vendors(active_only=active_only))


@app.get("/api/scm/vendors/{vendor_id}")
def scm_vendor_detail(vendor_id: int, current_user: dict = Depends(require_manager)):
    return _ok(scm_service.get_vendor_by_id(vendor_id))


@app.post("/api/scm/vendors")
def scm_vendor_create(body: VendorCreate, current_user: dict = Depends(require_admin)):
    """Create a vendor. name required; lead_time_days must be >= 1."""
    return _ok(scm_service.create_vendor(
        name=body.name,
        contact_email=body.contact_email,
        contact_phone=body.contact_phone,
        lead_time_days=body.lead_time_days,
        address=body.address,
        notes=body.notes,
        contact_person=body.contact_person,
        category=body.category,
        email_enabled=body.email_enabled,
        is_default=body.is_default,
    ))


@app.patch("/api/scm/vendors/{vendor_id}")
def scm_vendor_update(vendor_id: int, body: dict = Body(...), current_user: dict = Depends(require_admin)):
    """Patch a vendor's fields (e.g. email settings). Admin only."""
    return _ok(scm_service.update_vendor(vendor_id, body or {}))


@app.delete("/api/scm/vendors/{vendor_id}")
def scm_vendor_delete(vendor_id: int, current_user: dict = Depends(require_admin)):
    """Soft-delete (deactivate) a vendor. Admin only."""
    return _ok(scm_service.delete_vendor(vendor_id))


@app.post("/api/scm/vendors/{vendor_id}/email-test")
def test_vendor_email(vendor_id: int, current_user: dict = Depends(require_admin)):
    """Send a sample email to the vendor to verify the Brevo integration. Admin only."""
    with get_session() as session:
        vendor = session.get(Vendor, vendor_id)
        if not vendor:
            raise HTTPException(status_code=404, detail=f"Vendor #{vendor_id} not found.")
        if not vendor.contact_email:
            raise HTTPException(
                status_code=422,
                detail="This vendor has no email address. Add one first.",
            )
        result = email_service.send_test_email(vendor.contact_email, vendor.name)
        return _ok({
            "vendor_name": vendor.name,
            "email": vendor.contact_email,
            "email_result": result,
            "brevo_configured": email_service.is_configured(),
        })


@app.get("/api/scm/email-status")
def email_status(current_user: dict = Depends(require_any_staff)):
    """Report whether Brevo email is configured (frontend gates features on this)."""
    return _ok({
        "configured": email_service.is_configured(),
        "setup_url": "https://app.brevo.com/settings/keys/api",
        "env_vars_needed": ["BREVO_API_KEY", "BREVO_SENDER_EMAIL"],
    })


@app.get("/api/scm/purchase-orders")
def scm_purchase_orders(status: str = "", current_user: dict = Depends(require_finance)):
    """List purchase orders, optionally filtered by status."""
    return _ok(scm_service.get_all_purchase_orders(status_filter=status or None))


@app.get("/api/scm/purchase-orders/{po_id}")
def scm_po_detail(po_id: int, current_user: dict = Depends(require_finance)):
    return _ok(scm_service.get_purchase_order_by_id(po_id))


@app.post("/api/scm/purchase-orders")
def scm_po_create(body: PurchaseOrderCreate, current_user: dict = Depends(require_manager)):
    """Create a purchase order (DRAFT). created_by comes from the JWT."""
    expected = None
    if body.expected_date:
        try:
            expected = date.fromisoformat(body.expected_date.strip()[:10])
        except ValueError:
            raise HTTPException(status_code=422, detail="expected_date must be an ISO date (YYYY-MM-DD).")
    return _ok(scm_service.create_purchase_order(
        item_name=body.item_name,
        quantity=body.quantity,
        unit_cost=body.unit_cost,
        vendor_id=body.vendor_id,
        sku=body.sku,
        target_table=body.target_table,
        expected_date=expected,
        notes=body.notes,
        is_auto_generated=False,
        created_by_id=int(current_user["sub"]),
    ))


@app.patch("/api/scm/purchase-orders/{po_id}/status")
def scm_po_status(po_id: int, body: POStatusUpdate, current_user: dict = Depends(require_manager)):
    """Advance a PO's status. RECEIVED triggers the restock + finance automation. Admin only."""
    new_status = (body.status or "").strip().upper()
    if new_status not in ("SENT", "RECEIVED", "CANCELLED"):
        raise HTTPException(
            status_code=422,
            detail="status must be one of SENT, RECEIVED, CANCELLED.",
        )
    return _ok(scm_service.update_po_status(po_id, new_status))


@app.get("/api/scm/forecast")
def scm_forecast(current_user: dict = Depends(require_manager)):
    """Reorder forecast — items at/below reorder level with a suggested order qty."""
    return _ok(scm_service.get_reorder_forecast())


@app.post("/api/scm/auto-reorder")
def scm_auto_reorder(current_user: dict = Depends(require_admin)):
    """Manually trigger the auto-reorder scan (same job the scheduler runs). Admin only."""
    return _ok(scm_service.run_auto_reorder())
