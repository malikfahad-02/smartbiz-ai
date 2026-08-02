"""
production_service.py — Production & Manufacturing module for SmartBiz AI.

Manages Bill-of-Materials (BOM) rules and production batches. The critical piece is
update_batch_status: when a batch reaches FINISHED it runs an atomic inventory
automation — deduct raw materials (FIFO), add finished goods, and book a Production
EXPENSE — all in a single transaction that rolls back entirely on any failure.

SKU → item resolution: bom_items / production_batches store SKUs (not DB FKs, because
inventory_items.sku is non-unique). The existing stock helpers in database_execution
are NAME-based, so this module resolves a SKU to its canonical item_name via
inventory_items before calling them.

This module imports from database_agent and database_execution only — never from
main.py / app.py (keeps imports one-way).
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Optional

from fastapi import HTTPException
from sqlmodel import select

from tz_utils import local_now
from database_agent import (
    get_session,
    InventoryItem,
    RawMaterial,
    FinanceEntry,
    HREmployee,
    User,
    BOMItem,
    ProductionBatch,
)
from database_execution import _deduct_inventory_fifo, execute_inventory_upsert
from database_agent import AuditAction
from unit_constants import normalize_unit, is_valid_unit, DEFAULT_UNIT
import audit_service

logger = logging.getLogger(__name__)

# Lifecycle order and allowed forward transitions.
_STATUS_ORDER = {"PENDING": 0, "ASSEMBLING": 1, "QC": 2, "FINISHED": 3}
_ALLOWED_TRANSITIONS = {
    "PENDING": ["ASSEMBLING"],
    "ASSEMBLING": ["QC"],
    "QC": ["FINISHED"],
    "FINISHED": [],
}
_ACTIVE_STATUSES = ("PENDING", "ASSEMBLING", "QC")


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------
def _iso(value) -> Optional[str]:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _serialize_batch(b: ProductionBatch, today: date) -> dict:
    """Convert a ProductionBatch to a JSON-ready dict with derived fields."""
    days_until_deadline = (b.deadline - today).days if b.deadline else None
    is_overdue = bool(b.deadline and b.status != "FINISHED" and b.deadline < today)
    return {
        "batch_id": b.batch_id,
        "product_sku": b.product_sku,
        "product_name": b.product_name,
        "quantity_to_produce": b.quantity_to_produce,
        "unit_of_measure": getattr(b, "unit_of_measure", "pcs") or "pcs",
        "assigned_to": b.assigned_to,
        "assigned_to_name": b.assigned_to_name,
        "deadline": _iso(b.deadline),
        "status": b.status,
        "notes": b.notes,
        "created_by": b.created_by,
        "created_by_name": b.created_by_name,
        "created_at": _iso(b.created_at),
        "finished_at": _iso(b.finished_at),
        "days_until_deadline": days_until_deadline,
        "is_overdue": is_overdue,
        "status_order": _STATUS_ORDER.get(b.status, 99),
    }


# ---------------------------------------------------------------------------
# Read functions
# ---------------------------------------------------------------------------
def get_all_batches(status_filter: Optional[str] = None) -> list[dict]:
    """Return all production batches (newest first), optionally filtered by status."""
    today = local_now().date()
    with get_session() as session:
        stmt = select(ProductionBatch).order_by(ProductionBatch.created_at.desc())  # type: ignore[union-attr]
        batches = session.exec(stmt).all()
    result = [_serialize_batch(b, today) for b in batches]
    if status_filter:
        sf = status_filter.strip().upper()
        result = [r for r in result if r["status"] == sf]
    return result


def get_batch_by_id(batch_id: int) -> dict:
    """Return a single batch dict, or raise 404."""
    today = local_now().date()
    with get_session() as session:
        batch = session.get(ProductionBatch, batch_id)
        if not batch:
            raise HTTPException(status_code=404, detail=f"Production batch #{batch_id} not found.")
        return _serialize_batch(batch, today)


def get_production_kpis() -> dict:
    """Header KPIs for the Production page."""
    # `finished_at` is written via local_now() into a naive TIMESTAMP column, so it
    # reads back as naive local time. Build naive-local thresholds and defensively
    # strip any tzinfo from the DB values, so a naive datetime is never compared to
    # an aware one — which raised "can't compare offset-naive and offset-aware
    # datetimes". (local_now() is local +5, so UTC-based thresholds would be wrong.)
    now = local_now().replace(tzinfo=None)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_ago = now - timedelta(days=7)
    today = now.date()

    def _naive(dt: datetime) -> datetime:
        """Drop tzinfo so naive DB datetimes never mix with aware ones."""
        return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt

    with get_session() as session:
        batches = session.exec(select(ProductionBatch)).all()

    active = sum(1 for b in batches if b.status in _ACTIVE_STATUSES)
    finished_today = sum(
        1 for b in batches
        if b.status == "FINISHED" and b.finished_at and _naive(b.finished_at) >= today_start
    )
    units_week = sum(
        b.quantity_to_produce for b in batches
        if b.status == "FINISHED" and b.finished_at and _naive(b.finished_at) >= week_ago
    )
    overdue = sum(
        1 for b in batches
        if b.deadline and b.status != "FINISHED" and b.deadline < today
    )
    return {
        "active_batches": active,
        "finished_today": finished_today,
        "units_produced_week": units_week,
        "overdue_batches": overdue,
    }


# ---------------------------------------------------------------------------
# Batch creation
# ---------------------------------------------------------------------------
def create_batch(
    product_sku: str,
    quantity_to_produce: int,
    assigned_to_id: Optional[int],
    deadline: Optional[date],
    notes: Optional[str],
    created_by_id: int,
    cost_override: Optional[dict] = None,
) -> dict:
    """Create a new production batch with denormalized display names. Status=PENDING."""
    if not product_sku or not product_sku.strip():
        raise HTTPException(status_code=422, detail="product_sku is required.")
    if not quantity_to_produce or quantity_to_produce <= 0:
        raise HTTPException(status_code=422, detail="quantity_to_produce must be greater than 0.")

    today = local_now().date()
    with get_session() as session:
        # a) product must exist in inventory
        product = session.exec(
            select(InventoryItem).where(InventoryItem.sku == product_sku)
        ).first()
        if not product:
            raise HTTPException(
                status_code=422,
                detail=f"Product SKU not found in inventory: {product_sku}",
            )

        # b) employee (optional)
        assigned_name: Optional[str] = None
        if assigned_to_id is not None:
            emp = session.get(HREmployee, assigned_to_id)
            if not emp:
                raise HTTPException(status_code=422, detail=f"Employee not found: {assigned_to_id}")
            assigned_name = emp.full_name

        # c) creator
        creator = session.get(User, created_by_id)
        if not creator:
            raise HTTPException(status_code=422, detail=f"User not found: {created_by_id}")

        batch = ProductionBatch(
            product_sku=product_sku,
            product_name=product.item_name,
            quantity_to_produce=quantity_to_produce,
            # The produced quantity is measured in the finished product's own unit.
            unit_of_measure=getattr(product, "unit_of_measure", DEFAULT_UNIT) or DEFAULT_UNIT,
            assigned_to=assigned_to_id,
            assigned_to_name=assigned_name,
            deadline=deadline,
            status="PENDING",
            notes=notes,
            created_by=created_by_id,
            created_by_name=creator.name,
            created_at=local_now(),
        )
        session.add(batch)
        session.flush()          # assign batch_id without ending the transaction
        session.refresh(batch)

        # Optional per-batch cost override → saved as a batch-level ProductCostConfig
        # row in the SAME transaction, so it exists before the batch is FINISHED.
        if cost_override:
            from cost_service import save_batch_cost_override
            save_batch_cost_override(
                batch.batch_id, batch.product_sku, batch.product_name,
                cost_override, session,
            )

        session.commit()
        session.refresh(batch)
        logger.info("Production batch #%s created: %sx %s",
                    batch.batch_id, quantity_to_produce, product.item_name)
        audit_service.write_audit(
            action       = AuditAction.BATCH_CREATED,
            module       = "production",
            target_table = "production_batches",
            target_id    = batch.batch_id,
            description  = f"Production batch created: {batch.quantity_to_produce}x '{batch.product_name}' assigned to {batch.assigned_to_name or 'unassigned'} deadline={batch.deadline}",
            after_state  = {
                "batch_id": batch.batch_id, "product_sku": batch.product_sku,
                "product_name": batch.product_name, "quantity_to_produce": batch.quantity_to_produce,
                "assigned_to_name": batch.assigned_to_name, "deadline": str(batch.deadline) if batch.deadline else None,
                "status": batch.status, "created_by_name": batch.created_by_name,
            },
        )  # No session param — batch is already committed here.
        return _serialize_batch(batch, today)


# ---------------------------------------------------------------------------
# Status transitions (incl. the FINISHED inventory automation)
# ---------------------------------------------------------------------------
def update_batch_status(batch_id: int, new_status: str) -> dict:
    """Advance a batch through PENDING → ASSEMBLING → QC → FINISHED.

    The FINISHED transition runs the full inventory automation atomically.
    """
    new_status = (new_status or "").strip().upper()
    today = local_now().date()

    with get_session() as session:
        batch = session.get(ProductionBatch, batch_id)
        if not batch:
            raise HTTPException(status_code=404, detail=f"Production batch #{batch_id} not found.")

        # Idempotency: already finished → return current state, do not re-run automation.
        if batch.status == "FINISHED":
            return {
                "success": True,
                "batch_id": batch_id,
                "new_status": "FINISHED",
                "already_finished": True,
                "message": f"Batch #{batch_id} is already FINISHED.",
            }

        allowed = _ALLOWED_TRANSITIONS.get(batch.status, [])
        if new_status not in allowed:
            allowed_str = ", ".join(allowed) if allowed else "(none — terminal)"
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid status transition: cannot move from {batch.status} to "
                    f"{new_status}. Allowed next: {allowed_str}."
                ),
            )

        # ── Non-FINISHED transitions: simple status update ──────────────────
        if new_status != "FINISHED":
            before_status = batch.status        # capture BEFORE mutating
            batch.status = new_status
            session.add(batch)
            session.commit()
            logger.info("Production batch #%s status: → %s", batch_id, new_status)
            audit_service.write_audit(
                action       = AuditAction.BATCH_STATUS_CHANGED,
                module       = "production",
                target_table = "production_batches",
                target_id    = batch_id,
                description  = f"Production batch #{batch_id} status: {before_status} → {new_status}",
                before_state = {"batch_id": batch_id, "status": before_status},
                after_state  = {"batch_id": batch_id, "status": new_status},
            )  # already committed → fire-and-forget
            return {"success": True, "batch_id": batch_id, "new_status": new_status}

        # ── FINISHED transition: atomic inventory automation ────────────────
        try:
            boms = session.exec(
                select(BOMItem).where(BOMItem.finished_product_sku == batch.product_sku)
            ).all()
            if not boms:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"No Bill of Materials defined for product {batch.product_sku}. "
                        "Please define BOM rules before marking a batch as FINISHED."
                    ),
                )

            # Resolve + check ALL raw materials BEFORE deducting any (no partial deducts).
            # Raw materials now live in their OWN table (raw_materials), so both the
            # availability check and the FIFO deduction below read from RawMaterial.
            plans = []  # (bom, needed:int, canonical_name:str, unit_cost:float)
            for bom in boms:
                needed = math.ceil(batch.quantity_to_produce * bom.quantity_per_unit)
                inv_rows = session.exec(
                    select(RawMaterial).where(RawMaterial.sku == bom.raw_material_sku)
                ).all()
                if not inv_rows:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Raw material SKU not found in raw_materials: {bom.raw_material_sku}",
                    )
                canonical_name = inv_rows[0].item_name
                unit_cost = float(inv_rows[0].unit_cost or 0.0)
                available = sum(int(r.quantity or 0) for r in inv_rows)
                if available < needed:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Insufficient stock for raw material {bom.raw_material_sku}. "
                            f"Required: {needed}, Available: {available}"
                        ),
                    )
                plans.append((bom, needed, canonical_name, unit_cost))

            # All checks passed → deduct each raw material via FIFO from raw_materials.
            consumed = []
            total_raw_cost = 0.0
            for bom, needed, canonical_name, unit_cost in plans:
                res = _deduct_inventory_fifo(canonical_name, needed, session, target_table="raw_materials")
                if not res["success"]:
                    raise HTTPException(status_code=422, detail=res["error"])
                consumed.append({
                    "sku": bom.raw_material_sku,
                    "name": canonical_name,
                    "quantity_deducted": needed,
                    "unit_of_measure": getattr(bom, "unit_of_measure", "pcs") or "pcs",
                })
                total_raw_cost += unit_cost * needed

            # Finished-goods unit cost = sum(raw unit_cost * qty_per_unit).
            finished_unit_cost = round(
                sum(uc * bom.quantity_per_unit for bom, _, _, uc in plans), 2
            )

            # Add finished goods to inventory (existing name-based upsert).
            upsert = execute_inventory_upsert(
                {
                    "item_name": batch.product_name,
                    "sku": batch.product_sku,
                    "quantity": batch.quantity_to_produce,
                    "unit_of_measure": getattr(batch, "unit_of_measure", "pcs") or "pcs",
                    "unit_cost": finished_unit_cost,
                },
                session,
            )
            if not upsert["ok"]:
                raise HTTPException(status_code=422, detail=upsert["message"])

            # Book the production cost as an EXPENSE.
            total_raw_cost = round(total_raw_cost, 2)
            session.add(FinanceEntry(
                entry_type="EXPENSE",
                expense_category="Production",
                amount=total_raw_cost,
                description=(
                    f"Production batch #{batch_id}: "
                    f"{batch.quantity_to_produce}x {batch.product_name}"
                ),
                entry_date=local_now(),
            ))
            # Audit the production-cost EXPENSE (atomic with the commit below).
            audit_service.write_audit(
                action       = AuditAction.FINANCE_ENTRY_CREATED,
                module       = "finance",
                target_table = "finance_entries",
                description  = f"Production cost (EXPENSE) {total_raw_cost:.2f} for batch #{batch_id}: {batch.quantity_to_produce}x {batch.product_name}",
                after_state  = {"entry_type": "EXPENSE", "amount": total_raw_cost, "source": "production_finished", "batch_id": batch_id},
                session      = session,
            )

            # Costing: compute the finished-goods unit cost + selling price, update the
            # inventory rows, and write the BatchCostBreakdown audit record. Runs INSIDE
            # this transaction so it is atomic with the batch FINISHED commit below.
            from cost_service import compute_and_apply_batch_cost
            cost_summary = compute_and_apply_batch_cost(batch, session)

            # Finalize the batch.
            before_status = batch.status        # capture BEFORE mutating
            batch.status = "FINISHED"
            batch.finished_at = local_now()
            session.add(batch)

            session.commit()
            batch_unit = getattr(batch, "unit_of_measure", "pcs") or "pcs"
            deductions_desc = ", ".join(
                f"{c['quantity_deducted']} {c.get('unit_of_measure', 'pcs')} of {c['name']}"
                for c in consumed
            )
            logger.info(
                "Production batch #%s FINISHED: +%s %s %s, raw cost %.2f",
                batch_id, batch.quantity_to_produce, batch_unit, batch.product_name, total_raw_cost,
            )
            # Audit the status transition + the FINISHED-automation summary
            # (post-commit → fire-and-forget). The INVENTORY_DEDUCT_FIFO rows for
            # each raw material and the finished-goods INVENTORY_ADD/UPDATE row were
            # already written into the committed transaction above.
            audit_service.write_audit(
                action       = AuditAction.BATCH_FINISHED,
                module       = "production",
                target_table = "production_batches",
                target_id    = batch_id,
                description  = f"Production batch #{batch_id} status: {before_status} → FINISHED",
                before_state = {"batch_id": batch_id, "status": before_status},
                after_state  = {"batch_id": batch_id, "status": "FINISHED", "finished_at": batch.finished_at.isoformat() if batch.finished_at else None},
            )
            audit_service.write_audit(
                action       = AuditAction.BATCH_FINISHED,
                module       = "production",
                target_table = "production_batches",
                target_id    = batch_id,
                description  = f"FINISHED automation: {batch.quantity_to_produce} {batch_unit} of '{batch.product_name}' produced. Raw materials deducted: {deductions_desc}. Production cost: {total_raw_cost:.2f}",
                after_state  = {
                    "batch_id": batch_id,
                    "product_name": batch.product_name,
                    "quantity_produced": batch.quantity_to_produce,
                    "unit_of_measure": batch_unit,
                    "raw_materials_consumed": [{"sku": c["sku"], "quantity_consumed": c["quantity_deducted"], "unit": c.get("unit_of_measure", "pcs")} for c in consumed],
                    "production_cost": total_raw_cost,
                    "finished_at": batch.finished_at.isoformat() if batch.finished_at else None,
                },
            )
            return {
                "success": True,
                "batch_id": batch_id,
                "new_status": "FINISHED",
                "raw_materials_consumed": consumed,
                "finished_goods_added": batch.quantity_to_produce,
                "production_cost": total_raw_cost,
                "finance_entry_created": True,
                "cost_breakdown": cost_summary,
            }

        except HTTPException:
            session.rollback()
            raise
        except Exception as e:  # noqa: BLE001
            session.rollback()
            logger.error("Production batch %s FINISHED automation failed: %s", batch_id, e)
            raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# BOM functions
# ---------------------------------------------------------------------------
def _bom_to_dict(bom: BOMItem, raw_name: str, raw_unit_cost: float) -> dict:
    return {
        "bom_id": bom.bom_id,
        "finished_product_sku": bom.finished_product_sku,
        "raw_material_sku": bom.raw_material_sku,
        "raw_material_name": raw_name,
        "quantity_per_unit": bom.quantity_per_unit,
        "unit_of_measure": getattr(bom, "unit_of_measure", "pcs") or "pcs",
        "raw_material_unit_cost": raw_unit_cost,
        "extended_cost_per_unit": round(bom.quantity_per_unit * raw_unit_cost, 2),
        "created_at": _iso(bom.created_at),
    }


def get_bom_items(finished_product_sku: str) -> list[dict]:
    """All BOM rules for one finished product, enriched with raw-material name/cost."""
    with get_session() as session:
        boms = session.exec(
            select(BOMItem).where(BOMItem.finished_product_sku == finished_product_sku)
        ).all()
        out = []
        for bom in boms:
            raw = session.exec(
                select(RawMaterial).where(RawMaterial.sku == bom.raw_material_sku)
            ).first()
            raw_name = raw.item_name if raw else bom.raw_material_sku
            raw_cost = float(raw.unit_cost or 0.0) if raw else 0.0
            out.append(_bom_to_dict(bom, raw_name, raw_cost))
        return out


def get_all_bom_items() -> dict:
    """All BOM rules grouped by finished_product_sku, with per-product total cost."""
    with get_session() as session:
        boms = session.exec(select(BOMItem)).all()
        grouped: dict[str, dict] = {}
        for bom in boms:
            raw = session.exec(
                select(RawMaterial).where(RawMaterial.sku == bom.raw_material_sku)
            ).first()
            raw_name = raw.item_name if raw else bom.raw_material_sku
            raw_cost = float(raw.unit_cost or 0.0) if raw else 0.0

            entry = grouped.setdefault(bom.finished_product_sku, {
                "finished_product_sku": bom.finished_product_sku,
                "finished_product_name": None,
                "items": [],
                "total_cost_per_unit": 0.0,
            })
            item = _bom_to_dict(bom, raw_name, raw_cost)
            entry["items"].append(item)
            entry["total_cost_per_unit"] = round(
                entry["total_cost_per_unit"] + item["extended_cost_per_unit"], 2
            )

        # Fill finished product names.
        for sku, entry in grouped.items():
            fp = session.exec(
                select(InventoryItem).where(InventoryItem.sku == sku)
            ).first()
            entry["finished_product_name"] = fp.item_name if fp else sku
        return grouped


def create_bom_item(
    finished_product_sku: str,
    raw_material_sku: str,
    quantity_per_unit: float,
    unit_of_measure: str | None = None,
) -> dict:
    """Create a new BOM rule with validation."""
    if not finished_product_sku or not raw_material_sku:
        raise HTTPException(status_code=422, detail="Both SKUs are required.")
    if finished_product_sku == raw_material_sku:
        raise HTTPException(status_code=422, detail="A product cannot be its own raw material.")
    if quantity_per_unit is None or quantity_per_unit <= 0:
        raise HTTPException(status_code=422, detail="quantity_per_unit must be greater than 0.")

    # Normalise the requested unit (may be blank → resolved from the raw material below).
    requested_unit = normalize_unit(str(unit_of_measure)) if unit_of_measure else ""

    with get_session() as session:
        fp = session.exec(
            select(InventoryItem).where(InventoryItem.sku == finished_product_sku)
        ).first()
        if not fp:
            raise HTTPException(status_code=422, detail=f"Finished product SKU not found: {finished_product_sku}")
        # Raw materials now live in their own table.
        raw = session.exec(
            select(RawMaterial).where(RawMaterial.sku == raw_material_sku)
        ).first()
        if not raw:
            raise HTTPException(status_code=422, detail=f"Raw material SKU not found in raw_materials: {raw_material_sku}")

        existing = session.exec(
            select(BOMItem)
            .where(BOMItem.finished_product_sku == finished_product_sku)
            .where(BOMItem.raw_material_sku == raw_material_sku)
        ).first()
        if existing:
            raise HTTPException(
                status_code=409,
                detail=f"BOM rule already exists for {finished_product_sku} + {raw_material_sku}.",
            )

        # Resolve the BOM unit: use the caller's unit if valid, else inherit the
        # raw material's own unit, else the system default.
        if requested_unit and is_valid_unit(requested_unit):
            bom_unit = requested_unit
        else:
            bom_unit = getattr(raw, "unit_of_measure", None) or DEFAULT_UNIT

        bom = BOMItem(
            finished_product_sku=finished_product_sku,
            raw_material_sku=raw_material_sku,
            quantity_per_unit=quantity_per_unit,
            unit_of_measure=bom_unit,
            created_at=local_now(),
        )
        session.add(bom)
        session.commit()
        session.refresh(bom)
        return _bom_to_dict(bom, raw.item_name, float(raw.unit_cost or 0.0))


def delete_bom_item(bom_id: int) -> dict:
    """Delete a BOM rule, unless an active batch is using its finished product."""
    with get_session() as session:
        bom = session.get(BOMItem, bom_id)
        if not bom:
            raise HTTPException(status_code=404, detail=f"BOM rule #{bom_id} not found.")

        active = session.exec(
            select(ProductionBatch)
            .where(ProductionBatch.product_sku == bom.finished_product_sku)
            .where(ProductionBatch.status.in_(_ACTIVE_STATUSES))  # type: ignore[attr-defined]
        ).first()
        if active:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Cannot delete BOM rule: active production batch #{active.batch_id} "
                    f"is using product {bom.finished_product_sku}"
                ),
            )

        session.delete(bom)
        session.commit()
        return {"deleted": True, "bom_id": bom_id}
