"""
scm_service.py — Supply Chain Management for SmartBiz AI.

Owns vendors and purchase orders, plus the procurement automations:
  • RECEIVED automation — when a PO is received, restock its target table
    (inventory_items or raw_materials) and book a Procurement expense, atomically.
  • Auto-reorder — scan stock tables for items at/below reorder level and create
    DRAFT purchase orders (skipping items already covered by an open PO). Designed
    to be called by the APScheduler job in main.py; it NEVER raises.
  • Forecast — items needing reorder, with a suggested order quantity.

Reuses the inventory write/cache helpers in database_execution.py so restocking goes
through exactly the same FIFO/upsert path as the rest of the app (via target_table).
Imports only from database_agent / database_execution (one-way; never from main/app).
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import func
from sqlmodel import col, select

from tz_utils import local_now
from database_agent import (
    get_session,
    Vendor,
    PurchaseOrder,
    FinanceEntry,
    InventoryItem,
    RawMaterial,
)
from database_execution import execute_inventory_upsert, _refresh_grounding_cache
from database_agent import AuditAction
import audit_service

logger = logging.getLogger(__name__)

_OPEN_PO_STATUSES = ("DRAFT", "SENT")
_PO_ALLOWED_TRANSITIONS = {
    "DRAFT":     {"SENT", "RECEIVED", "CANCELLED"},
    "SENT":      {"RECEIVED", "CANCELLED"},
    "RECEIVED":  set(),
    "CANCELLED": set(),
}
_RESTOCK_TABLES = ("inventory_items", "raw_materials")
# How far above reorder_level the auto-reorder tops stock up to (× reorder_level).
_REORDER_TARGET_MULTIPLE = 2


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
def _iso(value) -> Optional[str]:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _vendor_to_dict(v: Vendor) -> dict:
    return {
        "vendor_id": v.vendor_id,
        "name": v.name,
        "contact_person": v.contact_person,
        "contact_email": v.contact_email,
        "contact_phone": v.contact_phone,
        "lead_time_days": v.lead_time_days,
        "address": v.address,
        "category": v.category,
        "notes": v.notes,
        "is_active": v.is_active,
        "is_default": v.is_default,
        "email_enabled": v.email_enabled,
        "created_at": _iso(v.created_at),
    }


def _po_to_dict(p: PurchaseOrder) -> dict:
    return {
        "po_id": p.po_id,
        "vendor_id": p.vendor_id,
        "vendor_name": p.vendor_name,
        "item_name": p.item_name,
        "sku": p.sku,
        "target_table": p.target_table,
        "quantity": p.quantity,
        "unit_cost": p.unit_cost,
        "total_cost": p.total_cost,
        "unit_of_measure": p.unit_of_measure,
        "status": p.status,
        "is_auto_generated": p.is_auto_generated,
        "expected_date": _iso(p.expected_date),
        "notes": p.notes,
        "received_quantity": p.received_quantity,
        "created_by_name": p.created_by_name,
        "created_at": _iso(p.created_at),
        "received_at": _iso(p.received_at),
        # Brevo email delivery tracking (set when a PO is advanced to SENT)
        "email_sent": p.email_sent,
        "email_sent_at": _iso(p.email_sent_at),
        "email_error": p.email_error,
    }


# ---------------------------------------------------------------------------
# Vendors
# ---------------------------------------------------------------------------
def get_all_vendors(active_only: bool = False) -> list[dict]:
    """All vendors (newest first); optionally only active ones."""
    with get_session() as session:
        stmt = select(Vendor).order_by(Vendor.created_at.desc())  # type: ignore[union-attr]
        vendors = session.exec(stmt).all()
    rows = [_vendor_to_dict(v) for v in vendors]
    if active_only:
        rows = [r for r in rows if r["is_active"]]
    return rows


def get_vendor_by_id(vendor_id: int) -> dict:
    with get_session() as session:
        v = session.get(Vendor, vendor_id)
        if not v:
            raise HTTPException(status_code=404, detail=f"Vendor #{vendor_id} not found.")
        return _vendor_to_dict(v)


def create_vendor(
    name: str,
    contact_email: Optional[str] = None,
    contact_phone: Optional[str] = None,
    lead_time_days: int = 7,
    address: Optional[str] = None,
    notes: Optional[str] = None,
    contact_person: Optional[str] = None,
    category: Optional[str] = None,
    email_enabled: bool = False,
    is_default: bool = False,
) -> dict:
    """Create a vendor. name is required; lead_time_days must be >= 1. Email alerts are
    force-disabled unless a contact_email is provided."""
    if not name or not name.strip():
        raise HTTPException(status_code=422, detail="Vendor name is required.")
    if lead_time_days is None or int(lead_time_days) < 1:
        raise HTTPException(status_code=422, detail="lead_time_days must be at least 1.")

    with get_session() as session:
        vendor = Vendor(
            name=name.strip(),
            contact_person=(contact_person or None),
            contact_email=(contact_email or None),
            contact_phone=(contact_phone or None),
            category=(category or None),
            lead_time_days=int(lead_time_days),
            address=(address or None),
            notes=(notes or None),
            email_enabled=bool(email_enabled) and bool(contact_email),
            is_default=bool(is_default),
            created_at=local_now(),
        )
        session.add(vendor)
        session.commit()
        session.refresh(vendor)
        logger.info("Vendor #%s created: %s", vendor.vendor_id, vendor.name)
        audit_service.write_audit(
            action="VENDOR_CREATED", module="scm", target_table="vendors",
            target_id=vendor.vendor_id,
            description=f"Vendor created: '{vendor.name}' lead_time={vendor.lead_time_days}d email={vendor.contact_email or '—'}",
            after_state={
                "vendor_id": vendor.vendor_id, "name": vendor.name,
                "contact_email": vendor.contact_email, "contact_phone": vendor.contact_phone,
                "lead_time_days": vendor.lead_time_days, "is_active": vendor.is_active,
            },
        )  # already committed → fire-and-forget
        return _vendor_to_dict(vendor)


_VENDOR_EDITABLE = (
    "name", "contact_person", "contact_email", "contact_phone",
    "address", "category", "lead_time_days", "email_enabled",
    "is_active", "is_default", "notes",
)


def update_vendor(vendor_id: int, data: dict) -> dict:
    """Patch an existing vendor. Only whitelisted fields are updated. Email alerts are
    force-disabled if the vendor has no contact_email."""
    with get_session() as session:
        vendor = session.get(Vendor, vendor_id)
        if not vendor:
            raise HTTPException(status_code=404, detail=f"Vendor #{vendor_id} not found.")
        for field in _VENDOR_EDITABLE:
            if field in data:
                setattr(vendor, field, data[field])
        if not vendor.contact_email:
            vendor.email_enabled = False
        session.add(vendor)
        session.commit()
        session.refresh(vendor)
        logger.info("Vendor #%s updated: %s", vendor.vendor_id, vendor.name)
        audit_service.write_audit(
            action="VENDOR_UPDATED", module="scm", target_table="vendors",
            target_id=vendor.vendor_id,
            description=f"Vendor updated: '{vendor.name}' email_enabled={vendor.email_enabled}",
            after_state=_vendor_to_dict(vendor),
        )  # already committed → fire-and-forget
        return _vendor_to_dict(vendor)


def delete_vendor(vendor_id: int) -> dict:
    """Soft-delete a vendor (is_active=False) so historical POs keep their vendor name."""
    with get_session() as session:
        vendor = session.get(Vendor, vendor_id)
        if not vendor:
            raise HTTPException(status_code=404, detail=f"Vendor #{vendor_id} not found.")
        vendor.is_active = False
        session.add(vendor)
        session.commit()
        logger.info("Vendor #%s soft-deleted: %s", vendor_id, vendor.name)
        audit_service.write_audit(
            action="VENDOR_DELETED", module="scm", target_table="vendors",
            target_id=vendor_id,
            description=f"Vendor deactivated: '{vendor.name}'",
            after_state={"vendor_id": vendor_id, "is_active": False},
        )  # already committed → fire-and-forget
    return {"deleted": True, "vendor_id": vendor_id}


# ---------------------------------------------------------------------------
# Purchase orders
# ---------------------------------------------------------------------------
def get_all_purchase_orders(status_filter: Optional[str] = None) -> list[dict]:
    with get_session() as session:
        stmt = select(PurchaseOrder).order_by(PurchaseOrder.created_at.desc())  # type: ignore[union-attr]
        pos = session.exec(stmt).all()
    rows = [_po_to_dict(p) for p in pos]
    if status_filter:
        sf = status_filter.strip().upper()
        rows = [r for r in rows if r["status"] == sf]
    return rows


def get_purchase_order_by_id(po_id: int) -> dict:
    with get_session() as session:
        p = session.get(PurchaseOrder, po_id)
        if not p:
            raise HTTPException(status_code=404, detail=f"Purchase order #{po_id} not found.")
        return _po_to_dict(p)


def create_purchase_order(
    item_name: str,
    quantity: int,
    unit_cost: float,
    vendor_id: Optional[int] = None,
    sku: Optional[str] = None,
    target_table: str = "inventory_items",
    expected_date: Optional[date] = None,
    notes: Optional[str] = None,
    is_auto_generated: bool = False,
    created_by_id: Optional[int] = None,
) -> dict:
    """Create a purchase order in DRAFT status (total_cost computed server-side)."""
    if not item_name or not item_name.strip():
        raise HTTPException(status_code=422, detail="item_name is required.")
    if not quantity or int(quantity) <= 0:
        raise HTTPException(status_code=422, detail="quantity must be greater than 0.")
    if target_table not in _RESTOCK_TABLES:
        target_table = "inventory_items"

    qty = int(quantity)
    cost = float(unit_cost or 0.0)

    with get_session() as session:
        vendor_name: Optional[str] = None
        if vendor_id is not None:
            vendor = session.get(Vendor, vendor_id)
            if not vendor:
                raise HTTPException(status_code=422, detail=f"Vendor not found: {vendor_id}")
            vendor_name = vendor.name

        po = PurchaseOrder(
            vendor_id=vendor_id,
            vendor_name=vendor_name,
            item_name=item_name.strip(),
            sku=(sku or None),
            target_table=target_table,
            quantity=qty,
            unit_cost=cost,
            total_cost=round(qty * cost, 2),
            status="DRAFT",
            is_auto_generated=is_auto_generated,
            expected_date=expected_date,
            notes=(notes or None),
            created_by=created_by_id,
            created_at=local_now(),
        )
        session.add(po)
        session.commit()
        session.refresh(po)
        logger.info("PO #%s created: %sx %s (%s)", po.po_id, qty, po.item_name,
                    "auto" if is_auto_generated else "manual")
        audit_service.write_audit(
            action="PO_CREATED", module="scm", target_table="purchase_orders",
            target_id=po.po_id,
            description=f"PO #{po.po_id} created: {po.quantity}x '{po.item_name}' from '{po.vendor_name or 'no vendor'}' auto_generated={po.is_auto_generated}",
            after_state={
                "po_id": po.po_id, "item_name": po.item_name, "sku": po.sku,
                "quantity": po.quantity, "unit_cost": po.unit_cost, "total_cost": po.total_cost,
                "vendor_name": po.vendor_name, "is_auto_generated": po.is_auto_generated, "status": po.status,
            },
        )  # already committed → fire-and-forget
        return _po_to_dict(po)


def update_po_status(po_id: int, new_status: str) -> dict:
    """Advance a PO through DRAFT → SENT → RECEIVED (or CANCELLED).

    The RECEIVED transition runs the procurement automation atomically: restock the
    PO's target table (FIFO/upsert) + book a Procurement EXPENSE, in one transaction
    that rolls back entirely on any failure. Idempotent if already RECEIVED.
    """
    new_status = (new_status or "").strip().upper()

    with get_session() as session:
        po = session.get(PurchaseOrder, po_id)
        if not po:
            raise HTTPException(status_code=404, detail=f"Purchase order #{po_id} not found.")

        if po.status == "RECEIVED":
            return {
                "success": True,
                "po_id": po_id,
                "new_status": "RECEIVED",
                "already_received": True,
                "message": f"PO #{po_id} is already RECEIVED.",
            }

        allowed = _PO_ALLOWED_TRANSITIONS.get(po.status, set())
        if new_status not in allowed:
            allowed_str = ", ".join(sorted(allowed)) if allowed else "(none — terminal)"
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid status transition: cannot move from {po.status} to "
                    f"{new_status}. Allowed next: {allowed_str}."
                ),
            )

        # ── Non-RECEIVED transitions: simple status update ──────────────────
        if new_status != "RECEIVED":
            before_status = po.status           # capture BEFORE mutating
            po.status = new_status
            session.add(po)
            session.commit()
            logger.info("PO #%s status: → %s", po_id, new_status)
            audit_service.write_audit(
                action="PO_STATUS_CHANGED", module="scm", target_table="purchase_orders",
                target_id=po_id,
                description=f"PO #{po_id} status: {before_status} → {new_status}",
                before_state={"po_id": po_id, "status": before_status},
                after_state={"po_id": po_id, "status": new_status},
            )  # already committed → fire-and-forget

            result = {"success": True, "po_id": po_id, "new_status": new_status}
            # On SENT, email the vendor the PO (Brevo, best-effort — never rolls the PO
            # back; status is already committed above). Skipped silently unless the vendor
            # has email_enabled + a contact_email and Brevo is configured. The delivery
            # result is persisted on the PO (email_* columns) in a second commit.
            if new_status == "SENT":
                from email_service import send_po_email
                vendor = session.get(Vendor, po.vendor_id)
                email_res = {"success": False, "error": "Vendor not found or email disabled"}
                if vendor and vendor.email_enabled and vendor.contact_email:
                    email_res = send_po_email(
                        vendor_email=vendor.contact_email,
                        vendor_name=vendor.name,
                        item_name=po.item_name,
                        item_sku=po.sku or "",
                        quantity_ordered=po.quantity,
                        unit=po.unit_of_measure or "pcs",
                        expected_delivery=po.expected_date,
                        notes=po.notes,
                        po_id=po.po_id,
                    )
                    po.email_sent = bool(email_res.get("success"))
                    po.email_sent_at = local_now() if email_res.get("success") else None
                    po.email_error = None if email_res.get("success") else email_res.get("error")
                    session.add(po)
                    session.commit()
                result["email"] = email_res
            return result

        # ── RECEIVED transition: atomic restock + finance, rollback on failure ──
        before_status = po.status               # capture BEFORE mutating
        try:
            target_table = po.target_table if po.target_table in _RESTOCK_TABLES else "inventory_items"

            upsert = execute_inventory_upsert(
                {
                    "item_name": po.item_name,
                    "sku": po.sku,
                    "quantity": po.quantity,
                    "unit_cost": po.unit_cost,
                },
                session,
                target_table,
            )
            if not upsert["ok"]:
                raise HTTPException(status_code=422, detail=upsert["message"])

            _procurement_cost = round(float(po.total_cost or 0.0), 2)
            session.add(FinanceEntry(
                entry_type="EXPENSE",
                expense_category="Procurement",
                amount=_procurement_cost,
                description=(
                    f"PO #{po_id} received: {po.quantity}x {po.item_name}"
                    + (f" from {po.vendor_name}" if po.vendor_name else "")
                ),
                entry_date=local_now(),
            ))
            # Audit the procurement EXPENSE (atomic with the commit below). The
            # INVENTORY_ADD/UPDATE row from execute_inventory_upsert was already
            # added to this same session.
            audit_service.write_audit(
                action="FINANCE_ENTRY_CREATED", module="finance", target_table="finance_entries",
                description=f"Procurement EXPENSE {_procurement_cost:.2f} for PO #{po_id}: {po.quantity}x {po.item_name}",
                after_state={"entry_type": "EXPENSE", "amount": _procurement_cost, "source": "po_received", "po_id": po_id},
                session=session,
            )

            po.status = "RECEIVED"
            po.received_at = local_now()
            session.add(po)

            session.commit()
            # Best-effort cache refresh AFTER the commit (never rolls back the write).
            _refresh_grounding_cache(target_table)
            logger.info("PO #%s RECEIVED: +%s %s into %s, expense %.2f",
                        po_id, po.quantity, po.item_name, target_table, po.total_cost)
            # Audit the transition + the RECEIVED-automation summary (post-commit).
            audit_service.write_audit(
                action="PO_STATUS_CHANGED", module="scm", target_table="purchase_orders",
                target_id=po_id,
                description=f"PO #{po_id} status: {before_status} → RECEIVED",
                before_state={"po_id": po_id, "status": before_status},
                after_state={"po_id": po_id, "status": "RECEIVED", "received_at": po.received_at.isoformat() if po.received_at else None},
            )
            audit_service.write_audit(
                action="PO_RECEIVED", module="scm", target_table="purchase_orders", target_id=po_id,
                description=f"PO received: {po.quantity}x '{po.item_name}' from '{po.vendor_name or 'no vendor'}' restocked to {target_table}. Cost: {_procurement_cost:.2f}",
                after_state={
                    "po_id": po_id, "sku": po.sku, "item_name": po.item_name,
                    "quantity_received": po.quantity, "unit_cost": po.unit_cost,
                    "vendor_name": po.vendor_name, "total_cost": _procurement_cost,
                    "target_table": target_table, "inventory_restocked": True, "finance_entry_created": True,
                },
            )
            return {
                "success": True,
                "po_id": po_id,
                "new_status": "RECEIVED",
                "restocked": {"item_name": po.item_name, "quantity": po.quantity, "target_table": target_table},
                "expense_booked": round(float(po.total_cost or 0.0), 2),
                "message": f"Received {po.quantity}x {po.item_name} — stock and finance updated.",
            }
        except HTTPException:
            session.rollback()
            raise
        except Exception as e:  # noqa: BLE001
            session.rollback()
            logger.error("PO %s RECEIVED automation failed: %s", po_id, e)
            raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Low-stock scan (shared by auto-reorder + forecast)
# ---------------------------------------------------------------------------
def _scan_low_stock(session) -> list[dict]:
    """Items at/below reorder level across both stock tables. Returns dicts with
    item_name, sku, current_qty, reorder_level, target_table, unit_cost.
    """
    out: list[dict] = []
    for table, Model in (("inventory_items", InventoryItem), ("raw_materials", RawMaterial)):
        try:
            rows = session.exec(
                select(
                    Model.item_name,
                    func.sum(Model.quantity).label("total_qty"),
                    func.min(Model.reorder_level).label("reorder_level"),
                    func.min(Model.sku).label("sku"),
                    func.avg(Model.unit_cost).label("unit_cost"),
                )
                .group_by(Model.item_name)
                .having(func.sum(Model.quantity) <= func.min(Model.reorder_level))
            ).all()
        except Exception as exc:  # noqa: BLE001
            logger.warning("low-stock scan of %s failed (skipping): %s", table, exc)
            continue
        for item_name, total_qty, reorder_level, sku, unit_cost in rows:
            out.append({
                "item_name": item_name,
                "sku": sku,
                "current_qty": int(total_qty or 0),
                "reorder_level": int(reorder_level or 0),
                "target_table": table,
                "unit_cost": round(float(unit_cost or 0.0), 2),
            })
    return out


# ---------------------------------------------------------------------------
# Auto-reorder (scheduler job) — NEVER raises
# ---------------------------------------------------------------------------
def run_auto_reorder() -> dict:
    """Scan stock for items at/below reorder level and create DRAFT purchase orders,
    skipping any item already covered by an open (DRAFT/SENT) PO. Tops stock up to
    _REORDER_TARGET_MULTIPLE × reorder_level using math.ceil.

    Designed for the APScheduler job: it catches everything and returns a summary
    rather than raising, so a bad row can never crash the scheduler or the app.
    """
    created = 0
    skipped = 0
    errors: list[str] = []
    try:
        with get_session() as session:
            low = _scan_low_stock(session)

            # SKUs / names already covered by an open PO → skip (avoid duplicates).
            open_pos = session.exec(
                select(PurchaseOrder).where(col(PurchaseOrder.status).in_(_OPEN_PO_STATUSES))  # type: ignore[attr-defined]
            ).all()
            covered_skus = {p.sku for p in open_pos if p.sku}
            covered_names = {(p.item_name or "").strip().lower() for p in open_pos}

            # Default vendor for auto POs: the first active vendor, if any.
            default_vendor = session.exec(
                select(Vendor).where(Vendor.is_active == True).order_by(Vendor.vendor_id)  # noqa: E712
            ).first()

            for item in low:
                try:
                    if item["sku"] and item["sku"] in covered_skus:
                        skipped += 1
                        continue
                    if item["item_name"].strip().lower() in covered_names:
                        skipped += 1
                        continue

                    target_qty = _REORDER_TARGET_MULTIPLE * item["reorder_level"]
                    needed = math.ceil(max(target_qty - item["current_qty"], item["reorder_level"] or 1))
                    if needed <= 0:
                        skipped += 1
                        continue

                    expected = None
                    if default_vendor and default_vendor.lead_time_days:
                        expected = (local_now() + timedelta(
                            days=int(default_vendor.lead_time_days))).date()

                    po = PurchaseOrder(
                        vendor_id=default_vendor.vendor_id if default_vendor else None,
                        vendor_name=default_vendor.name if default_vendor else None,
                        item_name=item["item_name"],
                        sku=item["sku"],
                        target_table=item["target_table"],
                        quantity=needed,
                        unit_cost=item["unit_cost"],
                        total_cost=round(needed * item["unit_cost"], 2),
                        status="DRAFT",
                        is_auto_generated=True,
                        expected_date=expected,
                        notes="Auto-generated by reorder scan (low stock).",
                        created_at=local_now(),
                    )
                    session.add(po)
                    # System-generated PO (no request user) → user_id/user_name stay None
                    # ("System" in the UI). Description flags auto_generated=True. Atomic
                    # with the single commit below; never raises.
                    audit_service.write_audit(
                        action="PO_CREATED", module="scm", target_table="purchase_orders",
                        description=f"Auto-reorder DRAFT PO: {needed}x '{po.item_name}' (auto_generated=True, low stock)",
                        after_state={
                            "item_name": po.item_name, "sku": po.sku, "quantity": needed,
                            "unit_cost": po.unit_cost, "total_cost": po.total_cost,
                            "vendor_name": po.vendor_name, "is_auto_generated": True, "status": "DRAFT",
                        },
                        session=session,
                    )
                    covered_skus.add(item["sku"])
                    covered_names.add(item["item_name"].strip().lower())
                    created += 1
                except Exception as item_exc:  # noqa: BLE001
                    errors.append(f"{item.get('item_name')}: {item_exc}")

            session.commit()
        logger.info("Auto-reorder: %d DRAFT PO(s) created, %d skipped, %d error(s)",
                    created, skipped, len(errors))
    except Exception as exc:  # noqa: BLE001
        logger.error("Auto-reorder failed (ignored): %s", exc)
        return {"created": created, "skipped": skipped, "errors": errors + [str(exc)], "ok": False}
    return {"created": created, "skipped": skipped, "errors": errors, "ok": True}


# ---------------------------------------------------------------------------
# Forecast (lazy-loaded tab)
# ---------------------------------------------------------------------------
def get_reorder_forecast() -> list[dict]:
    """Items needing reorder, with a suggested order quantity and whether an open PO
    already exists. Used by the Forecast tab (lazy-loaded on the frontend).
    """
    with get_session() as session:
        low = _scan_low_stock(session)
        open_pos = session.exec(
            select(PurchaseOrder).where(col(PurchaseOrder.status).in_(_OPEN_PO_STATUSES))  # type: ignore[attr-defined]
        ).all()
        covered_skus = {p.sku for p in open_pos if p.sku}
        covered_names = {(p.item_name or "").strip().lower() for p in open_pos}

    forecast: list[dict] = []
    for item in low:
        target_qty = _REORDER_TARGET_MULTIPLE * item["reorder_level"]
        suggested = math.ceil(max(target_qty - item["current_qty"], item["reorder_level"] or 1))
        has_open_po = (
            (item["sku"] and item["sku"] in covered_skus)
            or item["item_name"].strip().lower() in covered_names
        )
        forecast.append({
            **item,
            "suggested_order_qty": suggested,
            "has_open_po": bool(has_open_po),
        })
    # Most urgent first: lowest current stock at the top.
    forecast.sort(key=lambda r: r["current_qty"])
    return forecast


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
def get_scm_kpis() -> dict:
    """Header KPIs for the Supply Chain page."""
    now = local_now()
    month_start = datetime(now.year, now.month, 1)
    with get_session() as session:
        vendors = session.exec(select(Vendor)).all()
        pos = session.exec(select(PurchaseOrder)).all()

    active_vendors = sum(1 for v in vendors if v.is_active)
    open_pos = sum(1 for p in pos if p.status in _OPEN_PO_STATUSES)
    auto_draft_pos = sum(1 for p in pos if p.status == "DRAFT" and p.is_auto_generated)
    pending_value = round(sum(float(p.total_cost or 0.0) for p in pos if p.status in _OPEN_PO_STATUSES), 2)
    received_this_month = sum(
        1 for p in pos if p.status == "RECEIVED" and p.received_at and p.received_at >= month_start
    )
    spend_this_month = round(sum(
        float(p.total_cost or 0.0) for p in pos
        if p.status == "RECEIVED" and p.received_at and p.received_at >= month_start
    ), 2)
    return {
        "active_vendors": active_vendors,
        "open_pos": open_pos,
        "auto_draft_pos": auto_draft_pos,
        "pending_value": pending_value,
        "received_this_month": received_this_month,
        "spend_this_month": spend_this_month,
    }
