"""
admin_service.py — Admin & User management service for SmartBiz AI.

Provides three functions not already covered by inline main.py routes:
  - get_approved_leaves    : employees currently on approved leave (overlapping today)
  - update_user_profile    : update User.name and User.email with duplicate-email check
  - change_user_password   : verify current password, then hash and save the new one

All password operations reuse verify_password / get_password_hash from
database_agent.py (bcrypt-backed) — no additional dependency needed.
"""

from __future__ import annotations

from datetime import date

from fastapi import HTTPException
from sqlmodel import select, Session, col

from database_agent import (
    User,
    HREmployee,
    LeaveRequest,
    verify_password,
    get_password_hash,
)


# ── Approved Leaves ───────────────────────────────────────────────────────────

def get_approved_leaves(db_session: Session) -> list[dict]:
    """Return employees currently on approved leave (leave interval overlaps today)."""
    today = date.today()
    rows = db_session.exec(
        select(LeaveRequest, HREmployee)
        .join(HREmployee, col(LeaveRequest.employee_id) == col(HREmployee.employee_id))
        .where(LeaveRequest.status == "Approved")
        .where(LeaveRequest.start_date <= today)
        .where(LeaveRequest.end_date >= today)
    ).all()

    return [
        {
            "employee_id":    emp.employee_id,
            "employee_name":  emp.full_name,
            "start_date":     leave.start_date.isoformat(),
            "end_date":       leave.end_date.isoformat(),
            "reason":         leave.reason or "—",
            "is_paid_leave":  leave.is_paid_leave,
            "days_remaining": (leave.end_date - today).days + 1,
        }
        for leave, emp in rows
    ]


# ── Profile Update ────────────────────────────────────────────────────────────

def update_user_profile(
    user_id: int,
    name: str,
    email: str,
    db_session: Session,
) -> dict:
    """Update User.name and/or User.email. Rejects duplicate emails."""
    user = db_session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    if name and name.strip():
        user.name = name.strip()

    if email and email.strip():
        duplicate = db_session.exec(
            select(User).where(User.email == email.strip())
        ).first()
        if duplicate and duplicate.id != user_id:
            raise HTTPException(
                status_code=409,
                detail="Email is already in use by another account.",
            )
        user.email = email.strip()

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return {"success": True, "name": user.name, "email": user.email}


# ── Password Change ───────────────────────────────────────────────────────────

def change_user_password(
    user_id: int,
    current_password: str,
    new_password: str,
    db_session: Session,
) -> dict:
    """Verify current password with bcrypt, then hash and persist the new one."""
    user = db_session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    if not verify_password(current_password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Current password is incorrect.")

    if len(new_password) < 8:
        raise HTTPException(
            status_code=400,
            detail="New password must be at least 8 characters.",
        )

    user.hashed_password = get_password_hash(new_password)
    db_session.add(user)
    db_session.commit()
    return {"success": True, "message": "Password updated successfully."}
