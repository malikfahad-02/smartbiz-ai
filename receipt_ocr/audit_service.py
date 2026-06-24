"""
audit_service.py — Centralized audit logging for SmartBiz AI.

All financial, inventory, and HR writes append a row to audit_log via
these functions. This file is the single source of truth for audit writes.

RULES:
  1. Audit writes NEVER raise exceptions — a logging failure must NEVER
     roll back or fail a business transaction. All functions are wrapped
     in try/except and log failures at ERROR level without re-raising.
  2. Audit writes share the caller's session when one is provided, so the
     audit row commits atomically with the business write. If no session
     is provided, a new one is opened and committed immediately.
  3. This file has NO business logic — it only writes to audit_log.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from sqlmodel import Session

from database_agent import engine, AuditLog, AuditAction  # noqa: F401  (AuditAction re-exported)
from tz_utils import local_now

logger = logging.getLogger(__name__)

# ── Context holder — set once per request in main.py middleware ──────────────
# These module-level variables hold the current request's user context so
# service functions that don't receive current_user as a parameter can still
# log correctly. Thread-safe enough for single-threaded uvicorn; for multi-worker
# deployments, replace with contextvars.ContextVar.
_current_user_id:   Optional[int] = None
_current_user_name: Optional[str] = None
_current_ip:        Optional[str] = None


def set_request_context(user_id: int | None, user_name: str | None, ip: str | None) -> None:
    """Called by FastAPI middleware at the start of every authenticated request."""
    global _current_user_id, _current_user_name, _current_ip
    _current_user_id   = user_id
    _current_user_name = user_name
    _current_ip        = ip


def clear_request_context() -> None:
    """Called by FastAPI middleware at the end of every request."""
    global _current_user_id, _current_user_name, _current_ip
    _current_user_id   = None
    _current_user_name = None
    _current_ip        = None


def _model_to_dict(obj: Any) -> dict | None:
    """Convert a SQLModel instance to a plain dict for JSONB storage.
    Returns None if obj is None. Converts datetime to ISO strings."""
    if obj is None:
        return None
    try:
        d = {}
        for col in obj.__table__.columns:
            val = getattr(obj, col.name, None)
            if isinstance(val, datetime):
                val = val.isoformat()
            d[col.name] = val
        return d
    except Exception:
        return {"_error": "Could not serialize object"}


def write_audit(
    action:       str,
    module:       str,
    description:  str,
    target_table: str | None = None,
    target_id:    int | None = None,
    before_state: dict | None = None,
    after_state:  dict | None = None,
    user_id:      int | None = None,
    user_name:    str | None = None,
    ip_address:   str | None = None,
    session:      Session | None = None,
) -> None:
    """Append one audit row. Never raises — failures are logged and swallowed.

    When *session* is provided the row is added to that session and commits
    atomically with the business write (if the business write rolls back, so
    does the audit row — which is correct). When no session is provided a new
    session is opened and committed immediately (fire-and-forget).
    """
    try:
        row = AuditLog(
            user_id      = user_id      if user_id      is not None else _current_user_id,
            user_name    = user_name    if user_name    is not None else _current_user_name,
            ip_address   = ip_address   if ip_address   is not None else _current_ip,
            action       = action,
            module       = module,
            target_table = target_table,
            target_id    = target_id,
            description  = description,
            before_state = before_state,
            after_state  = after_state,
            created_at   = local_now(),
        )
        if session is not None:
            # Share the caller's session — commits atomically with the business write.
            session.add(row)
        else:
            # Open a new session for fire-and-forget audit writes.
            with Session(engine) as new_session:
                new_session.add(row)
                new_session.commit()
    except Exception as exc:
        # CRITICAL: never re-raise. A logging failure must NEVER affect the business operation.
        logger.error(
            "audit_service: FAILED to write audit row — action=%s description=%s error=%s",
            action, description, exc,
        )
