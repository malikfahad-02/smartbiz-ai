"""
main.py - FastAPI Gateway for SmartBiz AI.

Exposes the receipt OCR pipeline, chat engine, and database execution
as REST endpoints consumed by the React frontend.

Run:
    cd D:/FYP/receipt_ocr
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, date
from datetime import datetime as dt
from tz_utils import local_now
from typing import Any

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, UploadFile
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
from database_agent import engine, init_db, User, HREmployee, AttendanceLog, Customer, get_password_hash, verify_password, get_session, save_chat_message, get_recent_chat_history, cleanup_old_chats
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
from auth_middleware import create_access_token, get_current_user, require_admin
import production_service
import scm_service
import audit_service
from database_agent import AuditLog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest

logger = logging.getLogger(__name__)


# ============================================================================
# Lifespan - warm up DB on startup
# ============================================================================

@asynccontextmanager
async def lifespan(application: FastAPI):
    logger.info("SmartBiz AI API starting up...")
    init_db()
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
        scheduler = BackgroundScheduler(timezone="UTC")  # explicit tz — avoids tzlocal issues
        scheduler.add_job(
            scm_service.run_auto_reorder,   # the job itself never raises
            trigger=IntervalTrigger(hours=24),
            id="scm_auto_reorder",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()
        application.state.scheduler = scheduler
        logger.info("Auto-reorder scheduler started (every 24h).")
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:3000",
    ],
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
# Request / Response Models
# ============================================================================

class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    session_id: str = "default_user"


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
    current_user: dict = Depends(get_current_user),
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

@app.post("/api/chat")
async def chat(body: ChatRequest, current_user: dict = Depends(get_current_user)):
    """Chat with the SmartBiz AI assistant."""
    try:
        session_id = body.session_id or "default_user"

        with get_session() as db_session:
            # Prune messages older than 48 hours (lightweight — runs on every request)
            cleanup_old_chats(db_session)

            # Run LLM routing + DB read (if read_db intent)
            result = handle_chat(body.message, body.history, db_session=db_session, session_id=session_id)

        if result.get("intent") == "read_db":
            payload = result.get("payload", {})
            special = payload.get("special_action") if isinstance(payload, dict) else None

            if special == "run_payroll":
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

        result_dict: dict[str, Any] = dict(result)

        with get_session() as db_session:
            # Keep the response shape stable for the frontend.
            result_dict["proactive_alerts"] = []

            # Persist user turn and assistant turn in the same txn
            save_chat_message(session_id=session_id, role="user",
                              content=body.message, db_session=db_session)
            if result_dict.get("intent") in ("chat", "read_db", "system_file"):
                save_chat_message(session_id=session_id, role="assistant",
                                  content=result_dict.get("response", ""), db_session=db_session)
            db_session.commit()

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
def get_chat_history(session_id: str, current_user: dict = Depends(get_current_user)):
    """Return chat messages from the last 48 hours for the given session."""
    with get_session() as db_session:
        messages = get_recent_chat_history(session_id=session_id, db_session=db_session)
    return {"session_id": session_id, "messages": messages}


# ============================================================================
# GET /api/inventory/alerts
# ============================================================================

@app.get("/api/inventory/alerts")
def get_inventory_alerts(current_user: dict = Depends(get_current_user)):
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
async def execute_confirmed(body: ExecuteActionRequest, current_user: dict = Depends(get_current_user)):
    """Execute a user-confirmed HITL action payload."""
    try:
        payload = body.payload

        # ── Production order (Track B3): dedicated HITL action ───────────────
        if isinstance(payload, dict) and payload.get("action_type") == "create_production_batch":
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

@app.get("/api/data/{table}")
async def get_data(table: str, search: str = "", current_user: dict = Depends(get_current_user)):
    """Fetch rows from an ERP table as JSON array."""
    if table not in ALLOWED_TABLES:
        raise HTTPException(
            status_code=400,
            detail="Unknown table. Allowed: " + str(sorted(ALLOWED_TABLES)),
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

        # Role is derived from department (users table has no role column).
        role = "Admin" if user.department == "Admin" else "Employee"
        access_token = create_access_token({
            "sub": str(user.id),
            "role": role,
            "name": user.name,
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
            is_approved = True
            msg = "Admin account created successfully."
        else:
            department = body.department if body.department and body.department != "Pending" else "Pending"
            is_approved = False
            msg = "Account created successfully. Please wait for Admin approval."

        new_user = User(
            name=body.name,
            contact_number=body.contact_number,
            email=body.email,
            hashed_password=get_password_hash(body.password),
            department=department,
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
async def dashboard_stats(current_user: dict = Depends(get_current_user)):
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

        return _ok({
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
        })

    except Exception as exc:
        logger.exception("dashboard-stats failed")
        raise HTTPException(status_code=500, detail=str(exc))



# ============================================================================
# GET /api/hr/employee/{employee_id}
# ============================================================================

@app.get("/api/hr/employee/{employee_id}")
async def get_employee_by_id(employee_id: int):
    """Fetch a single HR employee by primary key."""
    with get_session() as session:
        employee = session.exec(
            select(HREmployee).where(HREmployee.employee_id == employee_id)
        ).first()
        if not employee:
            raise HTTPException(status_code=404, detail=f"No employee found with id={employee_id}")
        return _ok(employee.dict())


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
async def get_attendance(date: str = "", current_user: dict = Depends(require_admin)):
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
async def mark_attendance(body: AttendanceMarkRequest, current_user: dict = Depends(require_admin)):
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

# ============================================================================
# GET /api/customers  (CRM)
# ============================================================================

@app.get("/api/customers")
def get_all_customers(current_user: dict = Depends(get_current_user)):
    """Return all customers ordered by name for the HITL sales dropdown."""
    with get_session() as db_session:
        customers = db_session.exec(
            select(Customer).order_by(Customer.full_name)
        ).all()
        return [c.dict() for c in customers]


# ============================================================================
# GET /api/invoices/{filename}  (PDF invoice download)
# ============================================================================

@app.get("/api/invoices/{filename}")
def download_invoice(filename: str):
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
def top_products_endpoint(limit: int = 10, current_user: dict = Depends(get_current_user)):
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
def download_report(filename: str):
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
def generate_report(body: ReportGenerateRequest, current_user: dict = Depends(get_current_user)):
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
async def approved_leaves(current_user: dict = Depends(require_admin)):
    """Return employees currently on approved leave (overlapping today)."""
    with get_session() as db_session:
        return _ok(get_approved_leaves(db_session))


# ============================================================================
# PUT /api/users/update-profile
# ============================================================================

@app.put("/api/users/update-profile")
async def update_profile(body: ProfileUpdateBody, current_user: dict = Depends(get_current_user)):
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
async def change_password(body: PasswordChangeBody, current_user: dict = Depends(get_current_user)):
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


class BatchStatusUpdate(BaseModel):
    status: str


class BOMItemCreate(BaseModel):
    finished_product_sku: str
    raw_material_sku: str
    quantity_per_unit: float


@app.get("/api/production/kpis")
def production_kpis(current_user: dict = Depends(get_current_user)):
    """Header KPIs for the Production page."""
    return production_service.get_production_kpis()


@app.get("/api/production/batches")
def production_batches(status: str = "", current_user: dict = Depends(get_current_user)):
    """List production batches, optionally filtered by status."""
    return production_service.get_all_batches(status_filter=status or None)


@app.get("/api/production/batches/{batch_id}")
def production_batch_detail(batch_id: int, current_user: dict = Depends(get_current_user)):
    """Fetch a single production batch by id."""
    return production_service.get_batch_by_id(batch_id)


@app.post("/api/production/batches")
def production_batch_create(body: ProductionBatchCreate, current_user: dict = Depends(get_current_user)):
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
    )


@app.patch("/api/production/batches/{batch_id}/status")
def production_batch_status(batch_id: int, body: BatchStatusUpdate, current_user: dict = Depends(require_admin)):
    """Advance a batch's status. FINISHED triggers the inventory automation. Admin only."""
    new_status = (body.status or "").strip().upper()
    if new_status not in ("ASSEMBLING", "QC", "FINISHED"):
        raise HTTPException(
            status_code=422,
            detail="status must be one of ASSEMBLING, QC, FINISHED.",
        )
    return production_service.update_batch_status(batch_id, new_status)


@app.get("/api/production/bom")
def production_bom(product_sku: str = "", current_user: dict = Depends(get_current_user)):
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
    )


@app.delete("/api/production/bom/{bom_id}")
def production_bom_delete(bom_id: int, current_user: dict = Depends(require_admin)):
    """Delete a BOM rule (blocked if an active batch uses its product). Admin only."""
    return production_service.delete_bom_item(bom_id)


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
def scm_kpis(current_user: dict = Depends(get_current_user)):
    """Header KPIs for the Supply Chain page."""
    return _ok(scm_service.get_scm_kpis())


@app.get("/api/scm/vendors")
def scm_vendors(active_only: bool = False, current_user: dict = Depends(get_current_user)):
    """List vendors, optionally only active ones."""
    return _ok(scm_service.get_all_vendors(active_only=active_only))


@app.get("/api/scm/vendors/{vendor_id}")
def scm_vendor_detail(vendor_id: int, current_user: dict = Depends(get_current_user)):
    return _ok(scm_service.get_vendor_by_id(vendor_id))


@app.post("/api/scm/vendors")
def scm_vendor_create(body: VendorCreate, current_user: dict = Depends(get_current_user)):
    """Create a vendor. name required; lead_time_days must be >= 1."""
    return _ok(scm_service.create_vendor(
        name=body.name,
        contact_email=body.contact_email,
        contact_phone=body.contact_phone,
        lead_time_days=body.lead_time_days,
        address=body.address,
        notes=body.notes,
    ))


@app.get("/api/scm/purchase-orders")
def scm_purchase_orders(status: str = "", current_user: dict = Depends(get_current_user)):
    """List purchase orders, optionally filtered by status."""
    return _ok(scm_service.get_all_purchase_orders(status_filter=status or None))


@app.get("/api/scm/purchase-orders/{po_id}")
def scm_po_detail(po_id: int, current_user: dict = Depends(get_current_user)):
    return _ok(scm_service.get_purchase_order_by_id(po_id))


@app.post("/api/scm/purchase-orders")
def scm_po_create(body: PurchaseOrderCreate, current_user: dict = Depends(get_current_user)):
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
def scm_po_status(po_id: int, body: POStatusUpdate, current_user: dict = Depends(require_admin)):
    """Advance a PO's status. RECEIVED triggers the restock + finance automation. Admin only."""
    new_status = (body.status or "").strip().upper()
    if new_status not in ("SENT", "RECEIVED", "CANCELLED"):
        raise HTTPException(
            status_code=422,
            detail="status must be one of SENT, RECEIVED, CANCELLED.",
        )
    return _ok(scm_service.update_po_status(po_id, new_status))


@app.get("/api/scm/forecast")
def scm_forecast(current_user: dict = Depends(get_current_user)):
    """Reorder forecast — items at/below reorder level with a suggested order qty."""
    return _ok(scm_service.get_reorder_forecast())


@app.post("/api/scm/auto-reorder")
def scm_auto_reorder(current_user: dict = Depends(require_admin)):
    """Manually trigger the auto-reorder scan (same job the scheduler runs). Admin only."""
    return _ok(scm_service.run_auto_reorder())
