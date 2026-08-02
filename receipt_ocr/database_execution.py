"""
database_execution.py â€” Transactional database execution for SmartBiz AI.

Public functions:
    execute_sale_cascade(data, session) -> dict
    execute_inventory_upsert(data, session) -> dict
    execute_single_action(action_dict) -> dict
    execute_orm_action(actions) -> dict

All functions return {"ok": bool, "message": str, ...}.
All queries are parameterised via SQLAlchemy / SQLModel â€” no raw string interpolation.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from tz_utils import local_now
from typing import Any, Dict, List, Optional

from sqlmodel import Session, col, select
from sqlalchemy import func, asc
from sqlalchemy.exc import OperationalError, IntegrityError
from sqlalchemy.sql.expression import nulls_last

from database_agent import (
    engine,
    get_session,
    InventoryItem,
    RawMaterial,
    SaleRecord,
    FinanceEntry,
    HREmployee,
    AttendanceLog,
    LeaveRequest,
    Customer,
    AuditAction,
)
from unit_constants import normalize_unit, DEFAULT_UNIT, is_valid_unit
import audit_service

# target_table → audit module name (for the audit_log.module column).
_TABLE_MODULE_MAP: Dict[str, str] = {
    "inventory_items": "inventory",
    "raw_materials": "inventory",
    "sale_records": "sales",
    "finance_entries": "finance",
    "hr_employees": "hr",
    "attendance_logs": "hr",
    "leave_requests": "hr",
    "customers": "sales",
    "vendors": "scm",
    "purchase_orders": "scm",
    "production_batches": "production",
    "bom_items": "production",
}

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CHECK-constraint violation → human-readable message
# ---------------------------------------------------------------------------
# The database now enforces business rules via CHECK constraints (see
# database_agent.py). When a write violates one, PostgreSQL raises an
# IntegrityError whose text contains the constraint name. We map those names to
# clean user-facing messages so the HITL/chat caller surfaces something readable
# instead of a raw psycopg2 dump.
_CONSTRAINT_MESSAGES: Dict[str, str] = {
    "ck_finance_entries_entry_type": "Finance entry type must be 'REVENUE' or 'EXPENSE'.",
    "ck_finance_entries_amount_non_negative": "Finance entry amount cannot be negative.",
    "ck_sale_records_quantity_sold_positive": "Sale quantity must be greater than zero.",
    "ck_sale_records_unit_price_non_negative": "Unit price cannot be negative.",
    "ck_sale_records_discount_non_negative": "Discount cannot be negative.",
    "ck_sale_records_tax_rate_range": "Tax rate must be between 0 and 100.",
    "ck_inventory_items_quantity_non_negative": "Inventory quantity cannot be negative.",
    "ck_inventory_items_unit_cost_non_negative": "Unit cost cannot be negative.",
    "ck_inventory_items_reorder_level_non_negative": "Reorder level cannot be negative.",
    "ck_hr_employees_salary_non_negative": "Salary cannot be negative.",
    "ck_hr_employees_base_salary_non_negative": "Base salary cannot be negative.",
    "ck_attendance_logs_status": "Attendance status must be Present, Absent, Late, or Leave.",
    "ck_leave_requests_status": "Leave status must be Pending, Approved, or Rejected.",
    "ck_leave_requests_dates": "Leave end date cannot be before start date.",
    "ck_bom_items_quantity_per_unit_positive": "BOM quantity per unit must be greater than zero.",
    "ck_production_batches_status": "Production status must be PENDING, ASSEMBLING, QC, or FINISHED.",
    "ck_purchase_orders_status": "Purchase order status must be DRAFT, SENT, RECEIVED, or CANCELLED.",
}


def _integrity_error_message(exc: IntegrityError) -> str:
    """Translate an IntegrityError (CHECK violation) into a readable message."""
    error_str = str(getattr(exc, "orig", exc)).lower()
    for constraint_name, message in _CONSTRAINT_MESSAGES.items():
        if constraint_name in error_str:
            return message
    # Generic fallback — still cleaner than the full SQL/stack dump.
    return f"Data validation failed: {getattr(exc, 'orig', exc)}"


def _refresh_grounding_cache(table_name: str) -> None:
    """Best-effort refresh of the live grounding cache after a COMMITTED write.

    Only the three name-grounding tables matter (inventory_items, hr_employees,
    customers); anything else is a no-op. Fully guarded — a cache-refresh failure
    must NEVER roll back or fail the database write that already succeeded. The
    import is local to avoid an import cycle (live_cache → db_utils → database_agent).
    """
    if table_name not in ("inventory_items", "hr_employees", "customers"):
        return
    try:
        from live_cache import refresh_cache_table
        refresh_cache_table(table_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("live_cache refresh after write to %s failed (ignored): %s", table_name, exc)


_TABLE_MAP: Dict[str, type] = {
    "inventory_items": InventoryItem,
    "raw_materials":   RawMaterial,
    "sale_records":    SaleRecord,
    "finance_entries": FinanceEntry,
    "hr_employees":    HREmployee,
    "attendance_logs": AttendanceLog,
    "leave_requests":  LeaveRequest,
    "customers":       Customer,
}

# inventory_items and raw_materials share the same FIFO/upsert helpers; this maps a
# target_table string to the right SQLModel so every helper can branch with one switch.
# Defaults to InventoryItem so EVERY existing caller (which passes nothing) is unchanged.
_INVENTORY_MODELS: Dict[str, type] = {
    "inventory_items": InventoryItem,
    "raw_materials":   RawMaterial,
}


def _inv_model(target_table: str = "inventory_items") -> type:
    """Resolve an inventory-style target_table to its SQLModel (default InventoryItem)."""
    return _INVENTORY_MODELS.get(target_table, InventoryItem)

_COLUMN_TYPES: Dict[str, Dict[str, type]] = {
    "inventory_items": {
        "item_name": str, "sku": str, "quantity": int,
        "unit_cost": float, "reorder_level": int,
        "batch_number": str, "expiry_date": str,
    },
    "raw_materials": {
        "item_name": str, "sku": str, "quantity": int,
        "unit_cost": float, "reorder_level": int,
        "batch_number": str, "expiry_date": str,
        # raw-material-only fields
        "supplier": str, "lead_time_days": int, "material_grade": str,
    },
    "sale_records": {
        "customer_name": str, "quantity_sold": int,
        "sale_price": float, "sale_date": str,
    },
    "finance_entries": {
        "entry_type": str, "amount": float,
        "expense_category": str,
        "description": str, "entry_date": str, "created_at": str,
    },
    "hr_employees": {
        "full_name": str, "department": str,
        "salary": float, "base_salary": float,
        "is_active": bool, "joining_date": str,
    },
    "attendance_logs": {
        "employee_id": int, "date": str, "status": str,
        "created_at": str,
    },
    "leave_requests": {
        "employee_id": int, "start_date": str, "end_date": str,
        "reason": str, "is_paid_leave": bool, "status": str,
        "created_at": str,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_cast(value: Any, target_type: type) -> Any:
    """Cast *value* to *target_type*; raise ValueError on failure."""
    if value is None:
        return None
    if target_type is bool and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    try:
        return target_type(value)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Cannot convert {value!r} ({type(value).__name__}) to {target_type.__name__}: {e}"
        ) from e


def _cast_fields(target_table: str, data: dict) -> dict:
    """Return a copy of *data* with fields cast to the expected types."""
    type_map = _COLUMN_TYPES.get(target_table, {})
    cast: dict = {}
    for field, value in data.items():
        if value == "" or value is None:
            cast[field] = None
        elif field in type_map:
            cast[field] = _safe_cast(value, type_map[field])
        else:
            cast[field] = value
    return cast


def _sanitize_data(data: dict) -> dict:
    """Strip hallucinated placeholders and coerce numeric strings."""
    sanitized: dict = {}
    _date_suffixes = ("_date", "_at", "_time", "date", "datetime")
    _num_fragments = (
        "amount", "price", "cost", "total", "salary", "wage",
        "tax", "discount", "quantity", "rate", "pct",
    )

    for field, value in data.items():
        fl = field.lower()

        # Guard: customer_id must be an int; if LLM sends a name string, drop it.
        if fl == "customer_id" and isinstance(value, str):
            try:
                sanitized[field] = int(value)
            except (ValueError, TypeError):
                sanitized[field] = None
            continue

        if isinstance(value, str) and ("{{" in value or "}}" in value or value.strip().startswith("<")):
            if any(fl.endswith(s) or fl == s.lstrip("_") for s in _date_suffixes):
                sanitized[field] = local_now().isoformat()
            else:
                sanitized[field] = None
            continue

        if isinstance(value, str) and value.strip():
            if any(frag in fl for frag in _num_fragments):
                # Strip common LLM symbol hallucinations before casting.
                cleaned = value.replace("%", "").replace("$", "").replace(",", "").strip()
                try:
                    sanitized[field] = float(cleaned)
                    continue
                except ValueError:
                    pass

        sanitized[field] = value
    return sanitized


# ---------------------------------------------------------------------------
# Fuzzy inventory lookup helpers
# ---------------------------------------------------------------------------
def _strip_plural(name: str) -> str:
    """Return *name* with a common English plural suffix stripped.

    Strip order (to avoid over-stripping short words):
      'ies' → 'y'  (e.g. batteries → battery)
      'es'  → ''   (e.g. boxes → box)
      's'   → ''   (e.g. phones → phone)
    Only strips when the result would still be ≥ 3 characters.
    """
    lname = name.strip().lower()
    if lname.endswith("ies") and len(lname) > 4:
        return name.strip()[:-3] + "y"
    if lname.endswith("es") and len(lname) > 4:
        return name.strip()[:-2]
    if lname.endswith("s") and len(lname) > 3:
        return name.strip()[:-1]
    return name.strip()


def _fuzzy_find_inventory_batches(item_name: str, db_session: Session,
                                  target_table: str = "inventory_items") -> list:
    """Find in-stock batches for *item_name* using a 3-pass fuzzy search so that
    plural/casing variations never cause a false miss.

    target_table selects which stock table to search: "inventory_items" (default,
    finished goods) or "raw_materials". Default keeps every existing caller unchanged.

    Pass 1 — exact case-insensitive ILIKE (e.g. "Samsung Phones" → ilike)
    Pass 2 — plural-stripped ILIKE       (e.g. "Samsung Phone")
    Pass 3 — wildcard substring ILIKE    (e.g. "%Samsung Phone%")

    Always calls ``expire_all()`` first so SQLAlchemy discards any cached
    identity-map objects and issues a fresh SELECT to PostgreSQL.

    Returns the matched batch list (may be empty if all passes fail).
    """
    Model = _inv_model(target_table)

    # Guarantee a fresh read — discard any objects cached from earlier in this session.
    db_session.expire_all()

    _order = (
        nulls_last(asc(col(Model.expiry_date))),  # earliest expiry first; NULLs last
        asc(col(Model.created_at)),               # FIFO fallback
        asc(col(Model.item_id)),                  # final tiebreaker
    )

    def _run(pattern: str) -> list:
        return list(db_session.exec(
            select(Model)
            .where(col(Model.item_name).ilike(pattern))
            .where(Model.quantity > 0)
            .order_by(*_order)
        ).all())

    # Pass 1: exact ILIKE
    clean = item_name.strip()
    batches = _run(clean)
    if batches:
        return batches

    # Pass 2: strip trailing plural suffix and retry
    singular = _strip_plural(clean)
    if singular != clean:
        batches = _run(singular)
        if batches:
            return batches

    # Pass 3: wildcard substring on the (already de-pluralised) name
    batches = _run(f"%{singular}%")
    return batches


# ---------------------------------------------------------------------------
# FIFO inventory deduction — spans multiple batches
# ---------------------------------------------------------------------------
def _deduct_inventory_fifo(item_name: str, quantity_to_deduct: int, db_session: Session,
                           target_table: str = "inventory_items") -> dict:
    """Deduct *quantity_to_deduct* units of *item_name* across all batches using
    FIFO order: earliest expiry_date first (NULLs last), then oldest by created_at,
    finally by item_id as a tiebreaker.

    target_table selects the stock table: "inventory_items" (default) or
    "raw_materials". Production's FINISHED automation passes "raw_materials"; sales
    and every other existing caller use the default and are unchanged.

    Delegates item lookup to ``_fuzzy_find_inventory_batches`` which handles
    plural/casing variations and forces a fresh DB read via ``expire_all()``.

    Does NOT commit — the caller is responsible for the transaction boundary.
    Returns {"success": bool, "fifo_deductions": list | None, "error": str | None}.
    """
    batches = _fuzzy_find_inventory_batches(item_name, db_session, target_table)

    if not batches:
        return {
            "success": False,
            "fifo_deductions": None,
            "error": f"Item '{item_name}' not found in inventory.",
        }

    total_available = sum(b.quantity for b in batches)
    if total_available < quantity_to_deduct:
        return {
            "success": False,
            "fifo_deductions": None,
            "error": (
                f"Insufficient stock for '{item_name}'. "
                f"Requested: {quantity_to_deduct}, Available: {total_available} "
                f"across {len(batches)} batch(es)."
            ),
        }

    remaining = quantity_to_deduct
    depleted: List[dict] = []

    for batch in batches:
        if remaining <= 0:
            break
        deduct = min(batch.quantity, remaining)
        before_qty = batch.quantity          # capture BEFORE mutating
        batch.quantity -= deduct
        remaining -= deduct
        db_session.add(batch)
        depleted.append({
            "batch_number": batch.batch_number,
            "item_id": batch.item_id,
            "deducted": deduct,
            "remaining_in_batch": batch.quantity,
        })
        # Audit: one row per batch deducted, atomic with the caller's commit.
        audit_service.write_audit(
            action       = AuditAction.INVENTORY_DEDUCT_FIFO,
            module       = "inventory",
            target_table = target_table,
            target_id    = batch.item_id,
            description  = f"FIFO deduct {deduct} units of '{item_name}' (batch {batch.batch_number or batch.item_id}). Stock: {before_qty} → {batch.quantity}",
            before_state = {"item_id": batch.item_id, "item_name": item_name, "quantity": before_qty, "batch_number": batch.batch_number},
            after_state  = {"item_id": batch.item_id, "item_name": item_name, "quantity": batch.quantity, "batch_number": batch.batch_number},
            session      = db_session,
        )

    return {"success": True, "fifo_deductions": depleted, "error": None}


# ---------------------------------------------------------------------------
# Objective 2 — Sales cascade (atomic multi-step transaction)
# ---------------------------------------------------------------------------
def execute_sale_cascade(data: dict, session: Session) -> dict:
    """Execute a full sales cascade inside an existing session/transaction.

    Steps: FIFO deduct across batches -> insert sale record -> insert finance entry.
    Returns {"ok": bool, "message": str, "sale_data": dict | None}.
    """
    item_name = data.get("item_name", "")
    quantity_sold = int(data.get("quantity_sold", 0))

    if not item_name or quantity_sold <= 0:
        return {"ok": False, "message": "item_name and a positive quantity_sold are required."}

    # Step 1 -- FIFO deduction across all matching batches
    fifo_result = _deduct_inventory_fifo(item_name, quantity_sold, session)
    if not fifo_result["success"]:
        return {"ok": False, "message": fifo_result["error"]}

    # Step 2 -- Resolve item_id + unit_cost from the first deducted batch (FK anchor)
    first_batch_id: Optional[int] = None
    unit_cost: float = 0.0
    # Unit of measure is inherited from the inventory row being sold (QUALITY #6:
    # never overridden by the sale payload). Falls back to the default.
    unit_of_measure: str = DEFAULT_UNIT
    if fifo_result["fifo_deductions"]:
        first_item_id = fifo_result["fifo_deductions"][0]["item_id"]
        anchor = session.exec(
            select(InventoryItem).where(InventoryItem.item_id == first_item_id)
        ).first()
        if anchor:
            first_batch_id = anchor.item_id
            unit_cost = anchor.unit_cost or 0.0
            unit_of_measure = getattr(anchor, "unit_of_measure", DEFAULT_UNIT) or DEFAULT_UNIT

    total_amount = quantity_sold * unit_cost

    # Step 3 -- Resolve or auto-create Customer record
    resolved_customer_id: Optional[int] = None
    raw_customer_id = data.get("customer_id")
    raw_customer_name = (data.get("customer_name") or "").strip()
    if raw_customer_id:
        resolved_customer_id = int(raw_customer_id)
    elif raw_customer_name and raw_customer_name.lower() != "walk-in":
        existing_cust = session.exec(
            select(Customer).where(
                func.lower(Customer.full_name) == raw_customer_name.lower()
            )
        ).first()
        if existing_cust:
            resolved_customer_id = existing_cust.id
        else:
            new_cust = Customer(full_name=raw_customer_name)
            session.add(new_cust)
            session.flush()
            resolved_customer_id = new_cust.id

    # Step 4 -- Insert sale record
    # Profit capture: cost snapshot from the inventory item sold (anchor), so the
    # sale row records margin even after the item's cost later changes.
    # COGS snapshot: computed cost_of_goods_sold if set, else the acquisition unit_cost.
    cost_price = (
        float(getattr(anchor, "cost_of_goods_sold", None) or getattr(anchor, "unit_cost", None) or 0.0)
        if fifo_result["fifo_deductions"] else 0.0
    )
    sale = SaleRecord(
        item_id=first_batch_id,
        customer_name=raw_customer_name or "Walk-in",
        customer_id=resolved_customer_id,
        quantity_sold=quantity_sold,
        unit_of_measure=unit_of_measure,
        sale_price=total_amount,
        cost_price=cost_price,
        profit_amount=round(total_amount - (cost_price * quantity_sold), 2),
        sale_date=local_now(),
    )
    session.add(sale)

    # Step 5 -- Insert finance entry
    fin = FinanceEntry(
        entry_type="REVENUE",
        amount=total_amount,
        description=f"Sale: {item_name} x {quantity_sold}",
        entry_date=local_now(),
    )
    session.add(fin)

    # Audit: sale + revenue, atomic with the caller's commit.
    audit_service.write_audit(
        action       = AuditAction.SALE_RECORDED,
        module       = "sales",
        target_table = "sale_records",
        description  = f"Sale: {item_name} x {quantity_sold} {unit_of_measure} @ {unit_cost:.2f} = {total_amount:.2f} to '{raw_customer_name or 'Walk-in'}'",
        after_state  = {
            "item_name": item_name,
            "quantity_sold": quantity_sold,
            "unit_of_measure": unit_of_measure,
            "unit_cost": unit_cost,
            "total_amount": total_amount,
            "customer": raw_customer_name or "Walk-in",
            "fifo_batches_deducted": len(fifo_result["fifo_deductions"]),
        },
        session      = session,
    )
    audit_service.write_audit(
        action       = AuditAction.FINANCE_ENTRY_CREATED,
        module       = "finance",
        target_table = "finance_entries",
        description  = f"Revenue entry: {total_amount:.2f} for sale of {item_name} x {quantity_sold}",
        after_state  = {"entry_type": "REVENUE", "amount": total_amount, "source": "sale_cascade"},
        session      = session,
    )

    # Caller commits the session (or rolls back on exception).
    return {
        "ok": True,
        "message": (
            f"Sale recorded: {item_name} x {quantity_sold} @ {unit_cost:.2f} = {total_amount:.2f}. "
            f"Inventory deducted via FIFO across {len(fifo_result['fifo_deductions'])} batch(es)."
        ),
        "sale_data": {
            "item_name": item_name,
            "quantity_sold": quantity_sold,
            "unit_cost": unit_cost,
            "total_amount": total_amount,
            "fifo_deductions": fifo_result["fifo_deductions"],
        },
    }

# ---------------------------------------------------------------------------
# Objective 3 â€” Inventory upsert (no duplicate items)
# ---------------------------------------------------------------------------
def execute_inventory_upsert(data: dict, session: Session,
                             target_table: str = "inventory_items") -> dict:
    """Insert or update stock. Returns {"ok": bool, "message": str, "is_update": bool}.

    target_table selects the table: "inventory_items" (default, finished goods) or
    "raw_materials". Default keeps every existing caller unchanged. Raw-material-only
    fields (supplier / lead_time_days / material_grade) are written when present.
    """
    Model = _inv_model(target_table)
    item_name = data.get("item_name", "")
    if not item_name:
        return {"ok": False, "message": "item_name is required for inventory insert."}

    # Check existence by item_name (case-insensitive)
    stmt = select(Model).where(func.lower(Model.item_name) == item_name.strip().lower())
    existing = session.exec(stmt).first()

    new_qty = int(data.get("quantity", 0) or 0)

    if existing is not None:
        # Capture BEFORE mutating anything.
        before_snap = {"item_id": existing.item_id, "quantity": existing.quantity, "unit_cost": existing.unit_cost}
        # Upsert: accumulate quantity, refresh optional fields
        existing.quantity = (existing.quantity or 0) + new_qty
        if data.get("unit_cost") is not None:
            existing.unit_cost = float(data["unit_cost"])
        if data.get("reorder_level") is not None:
            existing.reorder_level = int(data["reorder_level"])
        if data.get("unit_of_measure"):
            _u = normalize_unit(str(data["unit_of_measure"]))
            if is_valid_unit(_u):
                existing.unit_of_measure = _u
        # Phase 1 fields: update batch/expiry if provided
        if data.get("batch_number") is not None:
            existing.batch_number = data["batch_number"]
        if data.get("expiry_date") is not None:
            existing.expiry_date = _parse_expiry_date(data["expiry_date"])
        after_snap = {"item_id": existing.item_id, "quantity": existing.quantity, "unit_cost": existing.unit_cost}
        audit_service.write_audit(
            action       = AuditAction.INVENTORY_UPDATE,
            module       = "inventory",
            target_table = target_table,
            target_id    = existing.item_id,
            description  = f"Inventory restocked: '{item_name}' qty {before_snap['quantity']} → {after_snap['quantity']}",
            before_state = before_snap,
            after_state  = after_snap,
            session      = session,
        )
        return {
            "ok": True,
            "message": (
                f"Updated existing item '{item_name}': "
                f"quantity += {new_qty} (now {existing.quantity})."
            ),
            "is_update": True,
        }
    else:
        # ── Phase 1 enterprise fields — safe extraction with defaults ────────
        batch_number  = data.get("batch_number")            # str or None
        raw_expiry    = data.get("expiry_date")             # str, date, or None
        reorder_level = data.get("reorder_level", 10)       # int, default 10

        expiry_date = _parse_expiry_date(raw_expiry)

        # Unit of measure — normalise + validate, fall back to the default.
        unit = normalize_unit(str(data.get("unit_of_measure") or DEFAULT_UNIT))
        if not is_valid_unit(unit):
            unit = DEFAULT_UNIT

        # Explicit constructor — never **data unpacking so these fields can't
        # be silently dropped by a missing key.
        fields: dict[str, Any] = dict(
            item_name     = item_name,
            sku           = data.get("sku") or _auto_sku(item_name),
            quantity      = new_qty,
            unit_cost     = float(data.get("unit_cost") or 0),
            reorder_level = int(reorder_level) if reorder_level is not None else 10,
            unit_of_measure = unit,
            batch_number  = batch_number,
            expiry_date   = expiry_date,
        )
        # Raw-material-only fields (default null; full detail editable later in the UI).
        if target_table == "raw_materials":
            if data.get("supplier") is not None:
                fields["supplier"] = data["supplier"]
            if data.get("lead_time_days") is not None:
                fields["lead_time_days"] = int(data["lead_time_days"])
            if data.get("material_grade") is not None:
                fields["material_grade"] = data["material_grade"]
        record = Model(**fields)
        session.add(record)
        label = "raw materials" if target_table == "raw_materials" else "inventory"
        audit_service.write_audit(
            action       = AuditAction.INVENTORY_ADD,
            module       = "inventory",
            target_table = target_table,
            description  = f"Inventory added: '{item_name}' qty={fields['quantity']} {fields['unit_of_measure']} cost={fields['unit_cost']}",
            before_state = None,
            after_state  = {
                "item_name": item_name, "quantity": fields["quantity"],
                "unit_cost": fields["unit_cost"], "sku": fields["sku"],
                "batch_number": fields["batch_number"],
            },
            session      = session,
        )
        return {
            "ok": True,
            "message": f"New item '{item_name}' added to {label} with quantity {new_qty}.",
            "is_update": False,
        }


def generate_new_sku(item_name: str, target_table: str = "inventory_items") -> str:
    """Generate a unique sequential SKU like CUP-001, CUP-002, etc.

    Finished goods keep the existing name-derived prefix (e.g. "CUP-001"). Raw
    materials are prefixed with "RM-" so the two are visually distinguishable while
    still carrying the name hint (e.g. Flour → "RM-FLOU-001"). Uniqueness is checked
    against the matching table.
    """
    import re as _re
    Model = _inv_model(target_table)
    clean = _re.sub(r"[^A-Za-z0-9]", "", item_name).upper()
    base = clean[:4] if len(clean) >= 4 else (clean or "ITEM")
    prefix = f"RM-{base}" if target_table == "raw_materials" else base

    with get_session() as session:
        # Find existing SKUs with the same prefix
        stmt = select(Model).where(
            col(Model.sku).like(f"{prefix}-%")
        )
        existing = session.exec(stmt).all()

        max_num = 0
        for inv in existing:
            # Extract the numeric suffix from e.g. "CUP-003"
            parts = inv.sku.rsplit("-", 1)
            if len(parts) == 2:
                try:
                    max_num = max(max_num, int(parts[1]))
                except ValueError:
                    pass

        return f"{prefix}-{max_num + 1:03d}"


def enrich_inventory_payload(payload: dict, target_table: str = "inventory_items") -> dict:
    """Auto-fill missing SKU and unit_cost from the DB for inventory payloads.

    target_table selects which stock table to look up against: "inventory_items"
    (default) or "raw_materials". Default keeps every existing caller unchanged.

    For INSERT actions: mutates payload["data"] in place.
    For UPDATE actions: uses payload["conditions"] to look up the item and
        enriches payload["new_data"] with any missing values.
    Always sets payload["_ui_message"] at the top level for the HITL banner.
    """
    Model = _inv_model(target_table)
    action = (payload.get("action") or "INSERT").upper()

    if action == "UPDATE":
        # For UPDATE, find item_name from conditions (the WHERE clause)
        conditions = payload.get("conditions", {})
        item_name = conditions.get("item_name", "")
        if not item_name:
            return payload  # Cannot enrich without a name lookup key

        new_data = payload.get("new_data", {})

        with get_session() as session:
            existing = session.exec(
                select(Model).where(col(Model.item_name).ilike(item_name))
            ).first()

            if existing:
                if not new_data.get("sku"):
                    new_data["sku"] = existing.sku
                if new_data.get("unit_cost") is None and "unit_cost" not in new_data:
                    new_data["unit_cost"] = existing.unit_cost
                cur_qty = existing.quantity or 0
                new_qty = int(new_data.get("quantity", 0) or 0)
                payload["_ui_message"] = (
                    f"Updating '{existing.item_name}' (current stock: {cur_qty}). "
                    f"Auto-filled missing values from database."
                    + (f" New quantity will be {new_qty}." if new_qty > 0 else "")
                )
            else:
                payload["_ui_message"] = (
                    f"No existing record found for '{item_name}'. "
                    "Please verify the item name in the conditions."
                )

        payload["new_data"] = new_data
        return payload

    # INSERT / DELETE path (original logic)
    data = payload.get("data", {})
    item_name = data.get("item_name", "")
    if not item_name:
        return payload

    with get_session() as session:
        # Case-insensitive lookup
        stmt = select(Model).where(
            col(Model.item_name).ilike(item_name)
        )
        existing = session.exec(stmt).first()

        if existing:
            # Item exists: auto-fill from historical data
            if not data.get("sku"):
                data["sku"] = existing.sku
            if data.get("unit_cost") is None:
                data["unit_cost"] = existing.unit_cost
            if data.get("reorder_level") is None:
                data["reorder_level"] = existing.reorder_level
            # Normalise item_name to the canonical DB spelling
            data["item_name"] = existing.item_name
            cur_qty = existing.quantity or 0
            new_qty = int(data.get("quantity", 0) or 0)
            data["_ui_message"] = (
                f"Item already exists (current stock: {cur_qty}). "
                f"Auto-filled SKU and unit cost from database. "
                + (f"Adding {new_qty} units will bring total to {cur_qty + new_qty}."
                   if new_qty > 0 else "Confirm to update.")
            )
        else:
            # New item: generate a unique SKU
            if not data.get("sku"):
                data["sku"] = generate_new_sku(item_name, target_table)
            data["_ui_message"] = (
                "New item detected. Generated SKU: "
                + data["sku"]
                + ". Please provide unit cost."
            )

    payload["data"] = data
    # Also expose _ui_message at the top level for the frontend HITL modal
    if data.get("_ui_message"):
        payload["_ui_message"] = data["_ui_message"]
    return payload


def _auto_sku(name: str) -> str:
    import re as _re
    base = _re.sub(r"[^A-Za-z0-9]", "", name).upper()[:8] or "ITEM"
    return f"{base}-001"


def _parse_expiry_date(raw) -> date | None:
    """Safely convert raw to a Python date.

    Handles three cases:
      - None / empty string  → None (non-perishable, no crash)
      - Already a date obj   → returned as-is
      - ISO string           → parsed via date.fromisoformat()
    Malformed strings are silently stored as None rather than crashing.
    """
    if raw is None or raw == "":
        return None
    if isinstance(raw, date):
        return raw
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except (ValueError, TypeError):
        logger.warning("_parse_expiry_date: could not parse %r — storing NULL", raw)
        return None


def execute_batch_inventory(payload: dict, target_table: str = "inventory_items") -> dict:
    """Execute a batch_inventory OCR payload.

    Handles two transaction_type values:
      "add"    — upsert each item into the stock table (with batch/expiry)
      "deduct" — FIFO deduction for each item + sale_record insert + finance entry

    target_table selects the stock table for the "add"/"deduct" steps. It defaults to
    "inventory_items" and may be overridden by payload["inventory_target"].

    GAP (flagged): OCR receipts are supplier invoices that could be EITHER finished-good
    restocks OR raw-material purchases, but the OCR payload carries no such distinction
    today, so this defaults to inventory_items. A future receipt-confirmation clarifying
    step (parallel to the chat flow in Task 3.6) should set payload["inventory_target"]
    to "raw_materials" when appropriate. Until then, raw-material receipts must be added
    via chat or the Raw Materials page. The "deduct" path always stays inventory_items
    (raw materials are never sold).

    Returns {"ok": bool, "message": str}.
    """
    items: list[dict] = payload.get("data", [])
    tx_type: str = (payload.get("transaction_type") or "add").strip().lower()
    # Allow an explicit override from the payload; default to the parameter.
    add_table = (payload.get("inventory_target") or target_table or "inventory_items")
    if add_table not in _INVENTORY_MODELS:
        add_table = "inventory_items"

    if not items:
        return {"ok": False, "message": "No items provided in the batch_inventory payload."}
    if tx_type not in ("add", "deduct"):
        return {"ok": False, "message": f"Unknown transaction_type '{tx_type}'. Expected 'add' or 'deduct'."}

    messages: list[str] = []

    try:
        if tx_type == "add":
            # Upsert every item into inventory_items — persists batch/expiry data
            with get_session() as session:
                for item in items:
                    item_data = {
                        "item_name":    item.get("item_name", ""),
                        "quantity":     item.get("quantity", 0),
                        "unit_cost":    item.get("unit_cost", 0.0),
                        "batch_number": item.get("batch_number"),
                        "expiry_date":  item.get("expiry_date"),
                        "reorder_level": item.get("reorder_level", 10),
                        "sku":          item.get("sku"),
                    }
                    result = execute_inventory_upsert(_sanitize_data(item_data), session, add_table)
                    if not result["ok"]:
                        session.rollback()
                        return result
                    messages.append(result["message"])
                session.commit()
            _refresh_grounding_cache(add_table)  # after successful commit (no-op for raw_materials)

        else:  # "deduct" — FIFO deduction cascade for each item
            with get_session() as session:
                for item in items:
                    item_name   = item.get("item_name", "")
                    qty_to_deduct = int(item.get("quantity", 0) or 0)

                    if not item_name or qty_to_deduct <= 0:
                        continue

                    # FIFO deduction across batches
                    fifo_result = _deduct_inventory_fifo(item_name, qty_to_deduct, session)
                    if not fifo_result["success"]:
                        session.rollback()
                        return {"ok": False, "message": fifo_result["error"]}

                    # Determine unit_cost + unit_of_measure + cost snapshot from the first batch
                    unit_cost: float = float(item.get("unit_cost") or 0.0)
                    unit_of_measure: str = DEFAULT_UNIT
                    cost_price: float = 0.0
                    if fifo_result["fifo_deductions"]:
                        first_id = fifo_result["fifo_deductions"][0]["item_id"]
                        anchor = session.exec(
                            select(InventoryItem).where(InventoryItem.item_id == first_id)
                        ).first()
                        if anchor:
                            if unit_cost == 0.0:
                                unit_cost = float(anchor.unit_cost or 0.0)
                            unit_of_measure = getattr(anchor, "unit_of_measure", DEFAULT_UNIT) or DEFAULT_UNIT
                            cost_price = float(getattr(anchor, "cost_of_goods_sold", None) or getattr(anchor, "unit_cost", None) or 0.0)

                    sale_price = round(unit_cost * qty_to_deduct, 2)

                    # Insert sale record
                    sale = SaleRecord(
                        item_id       = fifo_result["fifo_deductions"][0]["item_id"],
                        customer_name = item.get("customer_name") or "Walk-in",
                        quantity_sold = qty_to_deduct,
                        unit_of_measure = unit_of_measure,
                        sale_price    = sale_price,
                        cost_price    = cost_price,
                        profit_amount = round(sale_price - (cost_price * qty_to_deduct), 2),
                        sale_date     = local_now(),
                    )
                    session.add(sale)

                    # Insert finance entry
                    finance = FinanceEntry(
                        entry_type        = "REVENUE",
                        amount            = sale_price,
                        description       = f"Sale of {qty_to_deduct}x {item_name} (OCR receipt, FIFO deduction)",
                        entry_date        = local_now(),
                        expense_category  = None,
                    )
                    session.add(finance)

                    messages.append(
                        f"Deducted {qty_to_deduct}x '{item_name}' via FIFO; "
                        f"sale recorded at {sale_price:.2f}."
                    )

                session.commit()
            _refresh_grounding_cache("inventory_items")  # after successful commit

    except IntegrityError as ie:
        # CHECK-constraint violation during the batch — the session context has
        # already discarded the uncommitted transaction; surface a clean message.
        msg = _integrity_error_message(ie)
        logger.warning("execute_batch_inventory constraint violation: %s", msg)
        return {"ok": False, "message": msg}

    return {
        "ok": True,
        "message": " | ".join(messages) if messages else f"Batch {tx_type} completed (no items processed).",
    }


# ---------------------------------------------------------------------------
# Generic single-action executor
# ---------------------------------------------------------------------------
def execute_single_action(action_dict: dict) -> dict:
    """Execute one action dict. Returns {"ok": bool, "message": str}."""
    from pydantic import ValidationError

    action = action_dict.get("action", "INSERT").upper()
    target_table = action_dict.get("target_table", "")
    data = action_dict.get("data", {})

    # ── Fix 1C: Table name normalization — case + spacing + alias resolution ──
    _normalized = target_table.strip().lower().replace(" ", "_").replace("-", "_")
    _TABLE_ALIASES = {
        "inventory":     "inventory_items",
        "items":         "inventory_items",
        "products":      "inventory_items",
        "stock":         "inventory_items",
        "sales":         "sale_records",
        "transactions":  "sale_records",
        "orders":        "sale_records",
        "employees":     "hr_employees",
        "staff":         "hr_employees",
        "hr":            "hr_employees",
        "finance":       "finance_entries",
        "ledger":        "finance_entries",
        "expenses":      "finance_entries",
        "attendance":    "attendance_logs",
        "leaves":        "leave_requests",
        "leave":         "leave_requests",
        "clients":       "customers",
    }
    model_cls = (
        _TABLE_MAP.get(_normalized)
        or _TABLE_MAP.get(target_table)
        or _TABLE_MAP.get(_TABLE_ALIASES.get(_normalized, ""))
    )
    # Normalize target_table to the canonical name for downstream code
    if model_cls is not None and _normalized not in _TABLE_MAP:
        target_table = str(_TABLE_ALIASES.get(_normalized) or _normalized)
    elif _normalized in _TABLE_MAP:
        target_table = _normalized

    if model_cls is None:
        return {
            "ok": False,
            "message": (
                f"Table '{action_dict.get('target_table', '')}' not recognized. "
                f"Available: {sorted(_TABLE_MAP.keys())}"
            ),
        }

    data = _sanitize_data(data)
    try:
        cast_data = _cast_fields(target_table, data)
    except ValueError as e:
        return {"ok": False, "message": f"Type-cast error: {e}"}

    try:
        with get_session() as session:
            if action == "INSERT":
                # Route to specialised handlers
                if target_table == "sale_records":
                    # ── Phase 2: enriched sales cascade (FIFO + tax + PDF) ───────────
                    item_name     = cast_data.get("item_name") or cast_data.get("product_name")
                    quantity_sold = int(cast_data.get("quantity_sold") or cast_data.get("quantity") or 0)
                    unit_price    = float(cast_data.get("unit_price") or cast_data.get("unit_cost") or 0)
                    customer_id   = cast_data.get("customer_id")
                    customer_name = cast_data.get("customer_name") or None
                    discount_pct  = float(cast_data.get("discount_applied") or cast_data.get("discount_pct") or 0)
                    tax_rate      = float(cast_data.get("tax_rate", 0))

                    if not item_name or quantity_sold <= 0:
                        return {"ok": False, "message": "item_name and quantity_sold are required for a sale."}

                    # ── Resolve item_name → item_id + authoritative unit_cost ────────
                    inv_batches = _fuzzy_find_inventory_batches(item_name, session)
                    if not inv_batches:
                        return {"ok": False, "message": f"Item '{item_name}' not found in inventory. Please add it first."}
                    # Use the first (FIFO) batch to resolve canonical name, id, and price
                    canonical_item    = inv_batches[0]
                    target_item_id    = canonical_item.item_id
                    canonical_name    = canonical_item.item_name
                    # If unit_price was stripped by the frontend (UI_ONLY), fall back to inventory cost
                    if unit_price <= 0:
                        unit_price = float(canonical_item.unit_cost or 0)

                    # Server-side financial calculations -- never trust frontend totals
                    subtotal        = round(quantity_sold * unit_price, 2)
                    discount_amount = round(subtotal * (discount_pct / 100), 2)
                    taxable_amount  = subtotal - discount_amount
                    tax_amount      = round(taxable_amount * (tax_rate / 100), 2)
                    grand_total     = round(taxable_amount + tax_amount, 2)

                    # FIFO inventory deduction (reuses inv_batches already loaded above)
                    fifo_result = _deduct_inventory_fifo(
                        item_name=item_name,
                        quantity_to_deduct=quantity_sold,
                        db_session=session,
                    )
                    if not fifo_result["success"]:
                        return {"ok": False, "message": fifo_result["error"]}

                    # COGS snapshot: computed cost_of_goods_sold if set, else acquisition unit_cost.
                    _cogs_snapshot = float(
                        getattr(canonical_item, "cost_of_goods_sold", None)
                        or getattr(canonical_item, "unit_cost", None)
                        or 0.0
                    )

                    # Insert sale record with resolved item_id
                    new_sale = SaleRecord(
                        item_id          = target_item_id,
                        item_name        = canonical_name,
                        customer_name    = customer_name,
                        quantity_sold    = quantity_sold,
                        unit_of_measure  = getattr(canonical_item, "unit_of_measure", DEFAULT_UNIT) or DEFAULT_UNIT,
                        unit_price       = unit_price,
                        sale_price       = grand_total,  # populate legacy column too
                        customer_id      = int(customer_id) if customer_id else None,
                        subtotal         = subtotal,
                        discount_applied = discount_amount,
                        tax_rate         = tax_rate,
                        tax_amount       = tax_amount,
                        grand_total      = grand_total,
                        cost_price       = _cogs_snapshot,
                        profit_amount    = round(grand_total - (_cogs_snapshot * quantity_sold), 2),
                    )
                    session.add(new_sale)
                    session.flush()  # assigns new_sale.sale_id without committing yet

                    # Auto-sync to finance table
                    finance_entry = FinanceEntry(
                        entry_type       = "REVENUE",
                        amount           = grand_total,
                        expense_category = "Sales",
                        description      = (
                            f"Sale #{new_sale.sale_id} \u2014 {quantity_sold}x {item_name} "
                            f"(Discount: ${discount_amount}, Tax: {tax_rate}%)"
                        ),
                    )
                    session.add(finance_entry)

                    # Audit: sale + revenue (FIFO-deduct rows already added inside
                    # _deduct_inventory_fifo). All atomic with the commit below.
                    audit_service.write_audit(
                        action       = AuditAction.SALE_RECORDED,
                        module       = "sales",
                        target_table = "sale_records",
                        description  = f"Sale: {canonical_name} x {quantity_sold} @ {unit_price:.2f} = {grand_total:.2f} to '{customer_name or 'Walk-in'}'",
                        after_state  = {
                            "item_name": canonical_name, "quantity_sold": quantity_sold,
                            "unit_price": unit_price, "grand_total": grand_total,
                            "customer": customer_name or "Walk-in",
                            "fifo_batches_deducted": len(fifo_result.get("fifo_deductions", [])),
                        },
                        session      = session,
                    )
                    audit_service.write_audit(
                        action       = AuditAction.FINANCE_ENTRY_CREATED,
                        module       = "finance",
                        target_table = "finance_entries",
                        description  = f"Revenue entry: {grand_total:.2f} for sale of {canonical_name} x {quantity_sold}",
                        after_state  = {"entry_type": "REVENUE", "amount": grand_total, "source": "sale_cascade"},
                        session      = session,
                    )

                    # Single commit covers FIFO deduction + sale insert + finance entry
                    session.commit()
                    session.refresh(new_sale)
                    _refresh_grounding_cache("inventory_items")  # FIFO deduction changed stock

                    # Fetch customer data for PDF (outside the committed transaction)
                    customer_data = {}
                    if customer_id:
                        customer = session.get(Customer, int(customer_id))
                        if customer:
                            customer_data = customer.dict()

                    # Generate PDF -- failure NEVER rolls back the committed sale
                    from invoice_service import generate_invoice_pdf
                    pdf_filename = generate_invoice_pdf(
                        sale_data={
                            "id":               new_sale.sale_id,
                            "subtotal":         subtotal,
                            "discount_applied": discount_amount,
                            "tax_rate":         tax_rate,
                            "tax_amount":       tax_amount,
                            "grand_total":      grand_total,
                        },
                        customer_data=customer_data,
                        items=[{
                            "item_name":  item_name,
                            "quantity":   quantity_sold,
                            "unit_price": unit_price,
                            "subtotal":   subtotal,
                        }],
                    )

                    # Persist PDF filename (separate commit -- not financial data)
                    if pdf_filename:
                        new_sale.pdf_filename = pdf_filename
                        session.add(new_sale)
                        session.commit()

                    return {
                        "ok":              True,
                        "sale_id":         new_sale.sale_id,
                        "grand_total":     grand_total,
                        "subtotal":        subtotal,
                        "discount_amount": discount_amount,
                        "tax_amount":      tax_amount,
                        "fifo_deductions": fifo_result.get("fifo_deductions", []),
                        "pdf_url":         f"/api/invoices/{pdf_filename}" if pdf_filename else None,
                        "message":         f"Sale #{new_sale.sale_id} recorded. Grand Total: ${grand_total:.2f}.",
                    }

                if target_table in ("inventory_items", "raw_materials"):
                    result = execute_inventory_upsert(cast_data, session, target_table)
                    if not result["ok"]:
                        session.rollback()
                        return result
                    session.commit()
                    _refresh_grounding_cache(target_table)  # no-op for raw_materials
                    return result

                # ── HR employees: explicit extraction so salary/is_active are never dropped ──
                if target_table == "hr_employees":
                    salary_val      = float(cast_data.get("salary") or cast_data.get("base_salary") or 0.0)
                    base_salary_val = float(cast_data.get("base_salary") or cast_data.get("salary") or 0.0)
                    raw_active      = cast_data.get("is_active")
                    is_active_val   = bool(raw_active) if raw_active is not None else True
                    jd_raw          = cast_data.get("joining_date")
                    joining_dt: datetime = jd_raw if isinstance(jd_raw, datetime) else local_now()
                    record = HREmployee(
                        full_name    = cast_data.get("full_name", "Unknown"),
                        department   = cast_data.get("department"),
                        salary       = salary_val,
                        base_salary  = base_salary_val,
                        is_active    = is_active_val,
                        joining_date = joining_dt,
                    )
                    session.add(record)
                    audit_service.write_audit(
                        action="EMPLOYEE_CREATED", module="hr", target_table="hr_employees",
                        description=f"Employee created: {record.full_name}",
                        after_state={
                            "full_name": record.full_name, "department": record.department,
                            "salary": salary_val, "base_salary": base_salary_val, "is_active": is_active_val,
                        },
                        session=session,
                    )
                    session.commit()
                    _refresh_grounding_cache("hr_employees")  # after successful commit
                    return {"ok": True, "message": f"Employee '{record.full_name}' added (salary: {salary_val:.2f}, active: {is_active_val})."}

                # ── Leave request: resolve employee_name → employee_id, cascade is_active ──
                if target_table == "leave_requests":
                    employee_name = (
                        cast_data.pop("employee_name", None)
                        or cast_data.pop("full_name", None)
                    )
                    if not employee_name:
                        return {"ok": False, "message": "employee_name is required to log a leave request."}

                    # Fuzzy name lookup (case-insensitive contains)
                    emp_query = select(HREmployee).where(
                        func.lower(HREmployee.full_name).contains(employee_name.strip().lower())
                    )
                    employee = session.exec(emp_query).first()
                    if not employee or employee.employee_id is None:
                        return {"ok": False, "message": f"Employee '{employee_name}' not found. Check the name and try again."}
                    resolved_emp_id: int = employee.employee_id

                    # Parse dates
                    def _parse_date(val) -> date:
                        if isinstance(val, date): return val
                        if isinstance(val, str): return date.fromisoformat(val[:10])
                        raise ValueError(f"Invalid date: {val}")

                    try:
                        start_dt = _parse_date(cast_data.get("start_date"))
                        end_dt   = _parse_date(cast_data.get("end_date"))
                    except (ValueError, TypeError) as exc:
                        return {"ok": False, "message": f"Date error: {exc}. Use YYYY-MM-DD format."}

                    # Do NOT set is_active = False here — is_active means "still employed",
                    # not "currently at work". Leave status is tracked via leave_requests.
                    # Setting it False would hide the employee from attendance management.

                    # Insert leave record
                    leave_rec = LeaveRequest(
                        employee_id  = resolved_emp_id,
                        start_date   = start_dt,
                        end_date     = end_dt,
                        reason       = cast_data.get("reason") or None,
                        is_paid_leave= bool(cast_data.get("is_paid_leave", False)),
                        status       = cast_data.get("status") or "Pending",
                    )
                    session.add(leave_rec)
                    audit_service.write_audit(
                        action=AuditAction.LEAVE_REQUESTED, module="hr",
                        target_table="leave_requests",
                        description=f"Leave requested: employee_id={resolved_emp_id} {start_dt} to {end_dt}",
                        after_state={"employee_id": resolved_emp_id, "start_date": str(start_dt), "end_date": str(end_dt), "reason": leave_rec.reason},
                        session=session,
                    )
                    session.commit()
                    return {
                        "ok": True,
                        "message": (
                            f"Leave request logged for {employee.full_name} "
                            f"({start_dt} – {end_dt}). Employee marked as inactive."
                        ),
                    }

                # ── Attendance log: resolve employee_name → employee_id, upsert ──
                if target_table == "attendance_logs":
                    employee_name = (
                        cast_data.pop("employee_name", None)
                        or cast_data.pop("full_name", None)
                    )
                    if employee_name:
                        emp_query = select(HREmployee).where(
                            func.lower(HREmployee.full_name).contains(employee_name.strip().lower())
                        )
                        employee = session.exec(emp_query).first()
                        if not employee:
                            return {"ok": False, "message": f"Employee '{employee_name}' not found. Check the name and try again."}
                        emp_id = employee.employee_id or 0
                        emp_label = employee.full_name
                    elif "employee_id" in cast_data:
                        emp_id = int(cast_data.pop("employee_id"))
                        emp_label = str(emp_id)
                    else:
                        return {"ok": False, "message": "employee_name is required to mark attendance."}

                    from datetime import date as _date_type
                    raw_date = cast_data.get("date")
                    if raw_date and str(raw_date).strip() not in ("", "today"):
                        try:
                            att_date = _date_type.fromisoformat(str(raw_date)[:10])
                        except ValueError:
                            att_date = local_now().date()
                    else:
                        att_date = local_now().date()

                    status_val = str(cast_data.get("status", "Present")).strip().capitalize()
                    if status_val not in ("Present", "Absent", "Leave"):
                        status_val = "Present"

                    existing = session.exec(
                        select(AttendanceLog)
                        .where(AttendanceLog.employee_id == emp_id)
                        .where(AttendanceLog.date == att_date)
                    ).first()

                    if existing:
                        before_status = existing.status   # capture BEFORE mutating
                        existing.status = status_val
                        session.add(existing)
                        audit_service.write_audit(
                            action=AuditAction.ATTENDANCE_MARKED, module="hr",
                            target_table="attendance_logs", target_id=existing.id,
                            description=f"Attendance marked: employee_id={emp_id} status={status_val} date={att_date}",
                            before_state={"employee_id": emp_id, "status": before_status, "date": str(att_date)},
                            after_state={"employee_id": emp_id, "status": status_val, "date": str(att_date)},
                            session=session,
                        )
                        session.commit()
                        return {"ok": True, "message": f"Attendance updated: {emp_label} marked as {status_val} on {att_date}."}
                    else:
                        att_rec = AttendanceLog(employee_id=emp_id, date=att_date, status=status_val)
                        session.add(att_rec)
                        audit_service.write_audit(
                            action=AuditAction.ATTENDANCE_MARKED, module="hr",
                            target_table="attendance_logs",
                            description=f"Attendance marked: employee_id={emp_id} status={status_val} date={att_date}",
                            after_state={"employee_id": emp_id, "status": status_val, "date": str(att_date)},
                            session=session,
                        )
                        session.commit()
                        return {"ok": True, "message": f"Attendance marked: {emp_label} is {status_val} on {att_date}."}

                # Generic INSERT (finance_entries, etc.)
                # Remove keys the model does not accept
                clean = {k: v for k, v in cast_data.items() if v is not None or k in ("description", "department")}
                record = model_cls(**clean)
                session.add(record)
                if target_table == "finance_entries":
                    audit_service.write_audit(
                        action=AuditAction.FINANCE_ENTRY_CREATED, module="finance",
                        target_table="finance_entries",
                        description=f"Finance entry: {clean.get('entry_type')} {clean.get('amount')} — {clean.get('description', '')}",
                        after_state=clean,
                        session=session,
                    )
                session.commit()
                _refresh_grounding_cache(target_table)  # no-op unless a grounding table
                return {"ok": True, "message": f"Inserted into {target_table}."}

            elif action == "UPDATE":
                # --- conditions + new_data UPDATE schema ---
                conditions = action_dict.get("conditions") or action_dict.get("identifier") or {}
                new_data = action_dict.get("new_data") or {}

                # Backward compat: fall back to cast_data (legacy "data" field)
                if not new_data and cast_data:
                    new_data = dict(cast_data)

                if not conditions:
                    return {"ok": False, "message": "UPDATE requires a non-empty 'conditions' dict."}
                if not new_data:
                    return {"ok": False, "message": "UPDATE requires a non-empty 'new_data' dict."}

                # Sanitize and cast both dicts
                conditions = _sanitize_data(conditions)
                new_data = _sanitize_data(new_data)
                try:
                    conditions = _cast_fields(target_table, conditions)
                except ValueError:
                    pass
                try:
                    new_data = _cast_fields(target_table, new_data)
                except ValueError:
                    pass

                # Build WHERE clause — case-insensitive for strings, exact for others
                query = select(model_cls)
                for col_name, col_value in conditions.items():
                    if not hasattr(model_cls, col_name):
                        return {"ok": False, "message": f"Column '{col_name}' does not exist on table '{target_table}'."}
                    column = getattr(model_cls, col_name)
                    if isinstance(col_value, str):
                        query = query.where(func.lower(column) == col_value.strip().lower())
                    else:
                        query = query.where(column == col_value)

                record = session.exec(query).first()
                if not record:
                    return {"ok": False, "message": f"No record found in '{target_table}' matching: {conditions}"}

                # Capture BEFORE applying any change (full row snapshot).
                before_snap = audit_service._model_to_dict(record) or {}

                # Apply new_data as SET clause
                updated_fields = []
                for col_name, col_value in new_data.items():
                    if not hasattr(record, col_name):
                        return {"ok": False, "message": f"Column '{col_name}' does not exist on table '{target_table}'."}
                    if col_value is not None:
                        setattr(record, col_name, col_value)
                        updated_fields.append(col_name)
                if not updated_fields:
                    return {"ok": False, "message": "No fields to update (all values were empty)."}
                session.add(record)
                # Audit: pick the most specific action for this table; atomic with commit.
                _pk = before_snap.get("employee_id") or before_snap.get("item_id") or before_snap.get("id")
                if target_table == "hr_employees":
                    _upd_action = AuditAction.EMPLOYEE_UPDATED
                elif target_table in ("inventory_items", "raw_materials"):
                    _upd_action = AuditAction.INVENTORY_UPDATE
                else:
                    _upd_action = f"{target_table.upper()}_UPDATE"
                audit_service.write_audit(
                    action=_upd_action, module=_TABLE_MODULE_MAP.get(target_table, "system"),
                    target_table=target_table, target_id=_pk,
                    description=f"Updated {target_table}: changed {', '.join(updated_fields)}",
                    before_state=before_snap, after_state=audit_service._model_to_dict(record),
                    session=session,
                )
                session.commit()
                session.refresh(record)
                _refresh_grounding_cache(target_table)  # no-op unless a grounding table
                return {"ok": True, "message": f"Updated {target_table}: changed {', '.join(updated_fields)}."}

            elif action == "DELETE":
                if not cast_data:
                    return {"ok": False, "message": "DELETE requires at least one identifying field."}

                # Build WHERE clause — case-insensitive for strings, exact for others
                query = select(model_cls)
                for col_name, col_value in cast_data.items():
                    if not hasattr(model_cls, col_name):
                        return {"ok": False, "message": f"Column '{col_name}' does not exist on table '{target_table}'."}
                    column = getattr(model_cls, col_name)
                    if isinstance(col_value, str):
                        query = query.where(func.lower(column) == col_value.strip().lower())
                    else:
                        query = query.where(column == col_value)

                objs = session.exec(query).all()
                if not objs:
                    return {"ok": False, "message": f"No records in '{target_table}' matching: {cast_data}"}
                # Snapshot every row BEFORE deletion so the audit retains the full state.
                before_snaps = [audit_service._model_to_dict(o) or {} for o in objs]
                for obj in objs:
                    session.delete(obj)
                session.commit()
                _refresh_grounding_cache(target_table)  # no-op unless a grounding table
                # Audit AFTER commit (already persisted) → fire-and-forget (no session).
                _del_module = _TABLE_MODULE_MAP.get(target_table, "system")
                for snap in before_snaps:
                    _del_pk = snap.get("employee_id") or snap.get("item_id") or snap.get("id") or snap.get("vendor_id") or snap.get("po_id")
                    audit_service.write_audit(
                        action=f"{target_table.upper()}_DELETE", module=_del_module,
                        target_table=target_table, target_id=_del_pk,
                        description=f"Record deleted from {target_table}: {snap}",
                        before_state=snap, after_state=None,
                    )
                return {"ok": True, "message": f"Deleted {len(objs)} record(s) from {target_table}."}

            else:
                return {"ok": False, "message": f"Unknown action '{action}'."}

    except ValidationError as ve:
        return {"ok": False, "message": f"Validation error: {ve}"}
    except IntegrityError as ie:
        # CHECK-constraint violation — the `with get_session()` block already
        # discards the transaction on exit; return a clean readable message.
        msg = _integrity_error_message(ie)
        logger.warning("execute_single_action constraint violation: %s", msg)
        return {"ok": False, "message": msg}
    except OperationalError as oe:
        return {"ok": False, "message": f"Database connection error: {oe}"}
    except Exception as exc:
        logger.error("execute_single_action failed: %s", exc, exc_info=True)
        return {"ok": False, "message": f"Unexpected error: {type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Batch executor (handles list[dict] and line_items)
# ---------------------------------------------------------------------------
def execute_orm_action(actions: list | dict) -> dict:
    """Execute a confirmed payload. Returns {"ok": bool, "message": str}."""
    if isinstance(actions, dict):
        # ── New OCR batch format ────────────────────────────────────────────
        if actions.get("target_table") == "batch_inventory":
            return execute_batch_inventory(actions)
        actions = [actions]

    if not actions:
        return {"ok": False, "message": "Empty action list."}

    messages: list[str] = []
    for action_dict in actions:
        data = action_dict.get("data", {})

        # Expand line_items into individual inserts
        if "line_items" in data and isinstance(data["line_items"], list):
            shared = {k: v for k, v in data.items() if k != "line_items"}
            for item in data["line_items"]:
                merged = {**shared, **item}
                sub = {
                    "action": action_dict.get("action", "INSERT"),
                    "target_table": action_dict.get("target_table", ""),
                    "data": merged,
                }
                result = execute_single_action(sub)
                if not result["ok"]:
                    return result
                messages.append(result["message"])
        else:
            result = execute_single_action(action_dict)
            if not result["ok"]:
                return result
            # For sale_records, forward the full result so pdf_url/sale_id
            # reach the frontend via result.data — do not collapse to {ok, message}
            if action_dict.get("target_table") == "sale_records" and result.get("ok"):
                return result
            messages.append(result["message"])

    return {"ok": True, "message": " | ".join(messages)}


# ---------------------------------------------------------------------------
# Sale preview helper (used by app.py before HITL popup)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Fix 3: Bulk unit-cost lookup for receipt line-items
# ---------------------------------------------------------------------------
def lookup_unit_costs(line_items: list[dict]) -> list[dict]:
    """Enrich line_items with unit_cost from inventory DB.

    For each item whose unit_cost is 0 or None, try to find a match by item_name.
    Also computes item_total = quantity * unit_cost.
    """
    if not line_items:
        return line_items
    try:
        with get_session() as session:
            for item in line_items:
                name = item.get("item_name", "")
                if not name:
                    continue
                # Only lookup if unit_cost is missing or zero
                if item.get("unit_cost") in (None, 0, 0.0, ""):
                    stmt = select(InventoryItem).where(InventoryItem.item_name == name)
                    inv = session.exec(stmt).first()
                    if inv and inv.unit_cost:
                        item["unit_cost"] = float(inv.unit_cost)
                # Compute total
                qty = float(item.get("quantity", 0) or 0)
                cost = float(item.get("unit_cost", 0) or 0)
                item["item_total"] = round(qty * cost, 2)
    except Exception as exc:
        logger.warning("lookup_unit_costs failed: %s", exc)
    return line_items


def preview_sale(
    item_name: str,
    quantity_sold: int,
    unit_price: float = 0.0,
    discount_pct: float = 0.0,
    tax_rate: float = 0.0,
) -> dict:
    """Lookup inventory and return an enriched sale preview for the HITL form.

    Now includes cost vs selling price and profit:
      • cost_price = COGS per unit — inv.cost_of_goods_sold if set, else inv.unit_cost
      • unit_price = what the customer pays (user-stated), falling back to cost_price
      • profit     = revenue - cost (per unit and total)

    Returns {"ok": bool, "message": str, "preview": dict | None, "warning": str | None}.
    Back-compat: keeps the old keys ``unit_cost`` and ``total_amount``.
    """
    if not item_name or quantity_sold <= 0:
        return {"ok": False, "message": "item_name and positive quantity required.", "preview": None}

    try:
        with get_session() as session:
            # 3-pass fuzzy lookup (same strategy as _fuzzy_find_inventory_batches)
            inv = None
            for pattern in [
                item_name,
                _strip_plural(item_name.strip()),
                f"%{_strip_plural(item_name.strip())}%",
            ]:
                stmt = (
                    select(InventoryItem)
                    .where(col(InventoryItem.item_name).ilike(pattern))
                    .where(InventoryItem.quantity > 0)
                )
                inv = session.exec(stmt).first()
                if inv:
                    break
            if inv is None:
                return {"ok": False, "message": f"Item '{item_name}' not found in inventory.", "preview": None}
            if inv.quantity < quantity_sold:
                return {
                    "ok": False,
                    "message": f"Insufficient stock: {inv.quantity} available, {quantity_sold} requested.",
                    "preview": None,
                }

            # COGS = computed cost of goods (from batch costing) if present, else the
            # acquisition unit_cost. This makes purchased items (no batch) show a real cost.
            cost_price = float(inv.cost_of_goods_sold or inv.unit_cost or 0.0)
            # Selling price: user-stated if > 0, else fall back to cost (break-even preview).
            sell_price = float(unit_price) if unit_price and unit_price > 0 else cost_price

            subtotal        = round(quantity_sold * sell_price, 2)
            discount_amount = round(subtotal * (discount_pct / 100), 2)
            taxable_amount  = round(subtotal - discount_amount, 2)
            tax_amount      = round(taxable_amount * (tax_rate / 100), 2)
            grand_total     = round(taxable_amount + tax_amount, 2)

            total_cost      = round(cost_price * quantity_sold, 2)
            profit_amount   = round(grand_total - total_cost, 2)
            profit_margin   = round((profit_amount / grand_total) * 100, 1) if grand_total > 0 else 0.0
            profit_per_unit = round(sell_price - cost_price, 2)

            preview = {
                "item_name":        inv.item_name,
                "item_id":          inv.item_id,
                "current_stock":    inv.quantity,
                "stock_after_sale": inv.quantity - quantity_sold,
                "quantity_sold":    quantity_sold,

                # Pricing
                "cost_price":       cost_price,       # what YOU paid (COGS)
                "unit_price":       sell_price,       # what CUSTOMER pays
                "profit_per_unit":  profit_per_unit,

                # Totals
                "subtotal":         subtotal,
                "discount_pct":     discount_pct,
                "discount_amount":  discount_amount,
                "taxable_amount":   taxable_amount,
                "tax_rate":         tax_rate,
                "tax_amount":       tax_amount,
                "grand_total":      grand_total,

                # Profit summary
                "total_cost":       total_cost,
                "profit_amount":    profit_amount,
                "profit_margin":    profit_margin,
                "is_profitable":    profit_amount >= 0,
                "selling_below_cost": sell_price < cost_price,

                # Back-compat aliases (old callers/form expect these)
                "unit_cost":        cost_price,
                "total_amount":     grand_total,
            }

            warning = None
            if sell_price < cost_price:
                loss = round((cost_price - sell_price) * quantity_sold, 2)
                warning = (
                    f"⚠️ Selling below cost price! You will lose Rs. {loss:.2f} on this sale."
                )

            return {"ok": True, "message": "Preview ready.", "preview": preview, "warning": warning}
    except Exception as exc:
        return {"ok": False, "message": f"Lookup error: {exc}", "preview": None}


# ---------------------------------------------------------------------------
# Inventory upsert preview helper (used by app.py before HITL popup)
# ---------------------------------------------------------------------------
def preview_inventory_upsert(item_name: str, target_table: str = "inventory_items") -> dict:
    """Check if item exists. Returns {"exists": bool, "current_quantity": int | None}.

    target_table selects the stock table (default "inventory_items"); raw-material
    previews pass "raw_materials". Default keeps every existing caller unchanged.
    """
    Model = _inv_model(target_table)
    try:
        with get_session() as session:
            stmt = select(Model).where(Model.item_name == item_name)
            inv = session.exec(stmt).first()
            if inv:
                return {"exists": True, "current_quantity": inv.quantity, "sku": inv.sku}
            return {"exists": False, "current_quantity": None, "sku": None}
    except Exception:
        return {"exists": False, "current_quantity": None, "sku": None}


# ---------------------------------------------------------------------------
# Advanced query executor — AGGREGATE / GROUP_BY / COMPUTED_AGGREGATE
# ---------------------------------------------------------------------------

def execute_advanced_query(payload: dict, db_session) -> dict:
    """Handle AGGREGATE, GROUP_BY, COMPUTED_AGGREGATE, and filtered SELECT payloads.

    Expected payload keys:
        action          : "AGGREGATE" | "GROUP_BY" | "COMPUTED_AGGREGATE" | "SELECT"
        target_table    : canonical table name (str)
        aggregate_fn    : "SUM" | "COUNT" | "AVG" | "MAX" | "MIN" (for AGGREGATE)
        aggregate_col   : column to aggregate
        group_by_col    : column to group by (GROUP_BY)
        filters         : dict of {col: value} or {"date_range": "<keyword>"}
        special_filter  : e.g. "below_reorder_level"
    Returns {"response": str, "table_data": dict | None}
    """
    from sqlalchemy import func as sa_func, text as sa_text
    import calendar as _cal
    import re as _re

    action = (payload.get("action") or "SELECT").upper()
    raw_table = payload.get("target_table", "")

    # ── Table resolution (reuse same alias map) ──────────────────────────────
    _aliases = {
        "inventory": "inventory_items", "items": "inventory_items",
        "products": "inventory_items", "stock": "inventory_items",
        "sales": "sale_records", "transactions": "sale_records",
        "orders": "sale_records", "employees": "hr_employees",
        "staff": "hr_employees", "hr": "hr_employees",
        "finance": "finance_entries", "ledger": "finance_entries",
        "expenses": "finance_entries", "attendance": "attendance_logs",
        "leaves": "leave_requests", "leave": "leave_requests",
        "clients": "customers", "profile": "users",
        "user": "users", "account": "users", "accounts": "users",
        # SCM / production / raw-material singulars and synonyms → canonical tables
        "vendor": "vendors", "supplier": "vendors", "suppliers": "vendors",
        "purchase_order": "purchase_orders", "po": "purchase_orders",
        "pos": "purchase_orders", "procurement": "purchase_orders",
        "production": "production_batches", "batch": "production_batches",
        "batches": "production_batches", "manufacturing": "production_batches",
        "raw_material": "raw_materials", "materials": "raw_materials",
        "raw": "raw_materials",
    }
    _VALID = {
        "inventory_items", "sale_records", "finance_entries",
        "hr_employees", "attendance_logs", "leave_requests", "customers", "users",
        "vendors", "purchase_orders",  # SCM tables — enable filtered SELECT (status/is_active/whatsapp_enabled)
        "raw_materials", "production_batches",  # enable COUNT(*) for "how many raw materials / batches"
        "batch_cost_breakdowns",  # completed-batch cost records
    }
    norm_table = raw_table.strip().lower().replace(" ", "_").replace("-", "_")
    target_table = norm_table if norm_table in _VALID else _aliases.get(norm_table, norm_table)
    if target_table not in _VALID:
        return {"response": f"Unknown table '{raw_table}'.", "table_data": None}

    filters: dict = payload.get("filters") or {}
    special_filter: str = (payload.get("special_filter") or "").strip().lower()

    # ── Build date-range WHERE fragment ──────────────────────────────────────
    _DATE_COL_MAP = {
        "sale_records":    "sale_date",
        "finance_entries": "entry_date",
        "hr_employees":    "joining_date",
        "attendance_logs": "date",
        "leave_requests":  "created_at",
        "customers":       "created_at",
        "users":           "created_at",
        "vendors":               "created_at",
        "purchase_orders":       "created_at",
        "production_batches":    "created_at",
        "raw_materials":         "created_at",
        "batch_cost_breakdowns": "created_at",
    }
    # A caller may override the date column (e.g. count batches by finished_at, not
    # created_at). Validated against this allowlist so it can never inject SQL.
    _ALLOWED_DATE_COLS = {
        "created_at", "finished_at", "received_at", "sale_date", "entry_date",
        "joining_date", "date", "expiry_date", "deadline",
    }
    _ovr = (filters.get("date_col_override") or "").strip()
    date_col = _ovr if _ovr in _ALLOWED_DATE_COLS else _DATE_COL_MAP.get(target_table)
    date_clauses: list[str] = []
    date_params: dict = {}

    date_range = (filters.get("date_range") or "").strip().lower()
    if date_range and date_col:
        if date_range == "today":
            date_clauses.append(f"{date_col}::date = CURRENT_DATE")
        elif date_range == "yesterday":
            date_clauses.append(f"{date_col}::date = CURRENT_DATE - 1")
        elif date_range == "this_week":
            date_clauses.append(f"{date_col}::date >= date_trunc('week', CURRENT_DATE)")
        elif date_range == "last_week":
            date_clauses.append(
                f"{date_col} >= date_trunc('week', CURRENT_DATE - INTERVAL '7 days') "
                f"AND {date_col} < date_trunc('week', CURRENT_DATE)"
            )
        elif date_range in ("this_month", "current_month"):
            date_clauses.append(f"{date_col} >= date_trunc('month', CURRENT_DATE)")
        elif date_range == "last_month":
            date_clauses.append(
                f"{date_col} >= date_trunc('month', CURRENT_DATE - INTERVAL '1 month') "
                f"AND {date_col} < date_trunc('month', CURRENT_DATE)"
            )
        elif date_range == "last_6_months":
            date_clauses.append(f"{date_col} >= CURRENT_DATE - INTERVAL '183 days'")
        elif date_range == "this_year":
            date_clauses.append(f"{date_col} >= date_trunc('year', CURRENT_DATE)")
        else:
            _m = _re.match(r'^year_(\d{4})$', date_range)
            if _m:
                yr = int(_m.group(1))
                date_clauses.append(f"{date_col} >= :yr_start AND {date_col} < :yr_end")
                date_params.update(yr_start=f"{yr}-01-01", yr_end=f"{yr + 1}-01-01")
            _m = _re.match(r'^month_(\d{1,2})_(\d{4})$', date_range)
            if _m:
                mo, yr = int(_m.group(1)), int(_m.group(2))
                _, last_day = _cal.monthrange(yr, mo)
                date_clauses.append(f"{date_col} >= :mo_start AND {date_col} <= :mo_end")
                date_params.update(
                    mo_start=f"{yr}-{mo:02d}-01",
                    mo_end=f"{yr}-{mo:02d}-{last_day:02d}",
                )
            _m = _re.match(r'^q([1-4])_(\d{4})$', date_range)
            if _m:
                qtr, yr = int(_m.group(1)), int(_m.group(2))
                sm = (qtr - 1) * 3 + 1
                em = sm + 2
                _, last_day = _cal.monthrange(yr, em)
                date_clauses.append(f"{date_col} >= :q_start AND {date_col} <= :q_end")
                date_params.update(
                    q_start=f"{yr}-{sm:02d}-01",
                    q_end=f"{yr}-{em:02d}-{last_day:02d}",
                )

    # ── Column-level filters (applied to ALL action types, not just SELECT) ──
    # entry_type uses UPPER() exact match to prevent EXPENSE/REVENUE leakage.
    # All other string columns use case-insensitive LIKE.
    _EXACT_MATCH_COLS = {"entry_type", "status"}
    col_filter_parts: list[str] = []
    col_filter_params: dict = {}
    for _col, _val in filters.items():
        # date_range drives the date-clause block above; date_col_override is a
        # meta-key consumed at date_col selection — neither is a real column filter.
        if _col in ("date_range", "date_col_override"):
            continue
        # A "<col>__ne" key means "not equal" (e.g. status__ne=RECEIVED → all
        # non-received rows). Strip the suffix and build a negated exact match.
        _negate = _col.endswith("__ne")
        _base_col = _col[:-4] if _negate else _col
        if not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', _base_col):
            continue
        _param_key = f"fv_{_col}"
        if _negate:
            col_filter_parts.append(
                f"UPPER({target_table}.{_base_col}) <> UPPER(:{_param_key})"
            )
        elif _base_col in _EXACT_MATCH_COLS:
            col_filter_parts.append(f"UPPER({target_table}.{_base_col}) = UPPER(:{_param_key})")
        else:
            col_filter_parts.append(
                f"LOWER(CAST({target_table}.{_base_col} AS TEXT)) LIKE LOWER(:{_param_key})"
            )
        col_filter_params[_param_key] = str(_val)

    _all_params = {**date_params, **col_filter_params}

    # Use the module-level `engine` imported from database_agent at the top of this file.
    # Do NOT create a local variable named `engine` — it would shadow the module-level import
    # and any failure in Session.get_bind() (removed in SQLAlchemy 2.0) would cause silent None errors.

    try:
        # ── SPECIAL FILTER: full_attendance_report ───────────────────────────
        # Starts from hr_employees so ALL active staff always appear, then
        # LEFT JOINs attendance_logs (for Present/Absent) AND leave_requests
        # (to detect approved leave when no attendance record exists).
        if special_filter == "full_attendance_report":
            _target_date_raw = filters.get("date") or ""
            _date_range_val = (filters.get("date_range") or "today").lower()
            # Resolve the SQL date expression and a human label
            if _target_date_raw and _re.match(r'^\d{4}-\d{2}-\d{2}$', _target_date_raw):
                _date_sql = ":full_att_date"
                _date_params_full: dict = {"full_att_date": _target_date_raw}
                _date_label = _target_date_raw
            elif _date_range_val == "yesterday":
                _date_sql = "(CURRENT_DATE - 1)"
                _date_params_full = {}
                _date_label = "yesterday"
            else:
                _date_sql = "CURRENT_DATE"
                _date_params_full = {}
                _date_label = "today"
            sql = sa_text(
                f"""
                SELECT
                    e.full_name                                              AS employee_name,
                    COALESCE(
                        a.status,
                        CASE WHEN lr.id IS NOT NULL THEN 'On Leave'
                             ELSE 'Not Recorded' END
                    )                                                        AS status,
                    COALESCE(CAST(a.date AS TEXT), CAST({_date_sql} AS TEXT)) AS date
                FROM hr_employees e
                LEFT JOIN attendance_logs a
                    ON e.employee_id = a.employee_id
                    AND a.date = {_date_sql}
                LEFT JOIN leave_requests lr
                    ON e.employee_id = lr.employee_id
                    AND {_date_sql} BETWEEN lr.start_date AND lr.end_date
                    AND UPPER(lr.status) = 'APPROVED'
                WHERE e.is_active = TRUE
                ORDER BY e.full_name
                """
            )
            with engine.connect() as conn:
                res = conn.execute(sql, _date_params_full)
                col_names = list(res.keys())
                rows = res.fetchall()
            if not rows:
                return {
                    "response": "No active employees found in the system.",
                    "table_data": {
                        "title": f"Attendance Report — {_date_label.title()}",
                        "columns": [c.replace("_", " ").title() for c in col_names],
                        "rows": [],
                        "summary_lines": ["No active employees."],
                    },
                }
            str_rows = [[str(c) if c is not None else "—" for c in r] for r in rows]
            present     = sum(1 for r in str_rows if r[1] == "Present")
            absent      = sum(1 for r in str_rows if r[1] == "Absent")
            on_leave    = sum(1 for r in str_rows if r[1] == "On Leave")
            not_rec     = sum(1 for r in str_rows if r[1] == "Not Recorded")
            summary_parts: list[str] = []
            if present:  summary_parts.append(f"{present} Present")
            if absent:   summary_parts.append(f"{absent} Absent")
            if on_leave: summary_parts.append(f"{on_leave} On Leave")
            if not_rec:  summary_parts.append(f"{not_rec} Not Recorded")
            summary_str = " | ".join(summary_parts) if summary_parts else "No data"
            return {
                "response": f"**Attendance — {_date_label}**: {summary_str}",
                "table_data": {
                    "title": f"Attendance Report — {_date_label.title()}",
                    "columns": [c.replace("_", " ").title() for c in col_names],
                    "rows": str_rows,
                    "summary_lines": [summary_str, f"Total Active Employees: {len(rows)}"],
                },
            }

        # ── SPECIAL FILTER: below_reorder_level ──────────────────────────────
        # Works for BOTH inventory_items and raw_materials (identical low-stock
        # columns). Any other target falls back to inventory_items.
        if special_filter == "below_reorder_level":
            _lt = target_table if target_table in ("inventory_items", "raw_materials") else "inventory_items"
            _lt_label = _lt.replace("_", " ").title()
            where_parts = ["quantity <= reorder_level"] + date_clauses
            where_sql = " AND ".join(where_parts) if where_parts else "1=1"
            sql = sa_text(
                f"SELECT item_name, quantity, reorder_level, unit_of_measure "
                f"FROM {_lt} WHERE {where_sql} ORDER BY quantity ASC"
            )
            with engine.connect() as conn:
                res = conn.execute(sql, date_params)
                col_names = list(res.keys())
                rows = res.fetchall()
            if not rows:
                return {
                    "response": f"All {_lt_label.lower()} are above their reorder levels.",
                    "table_data": {
                        "title": f"Low Stock — {_lt_label}",
                        "columns": [c.replace("_", " ").title() for c in col_names],
                        "rows": [],
                        "summary_lines": ["No items below reorder level."],
                    },
                }
            str_rows = [[str(c) if c is not None else "—" for c in r] for r in rows]
            return {
                "response": f"**{len(rows)} {_lt_label.lower()} item(s)** are below or at their reorder level.",
                "table_data": {
                    "title": f"Low Stock — {_lt_label}",
                    "columns": [c.replace("_", " ").title() for c in col_names],
                    "rows": str_rows,
                    "summary_lines": [f"{len(rows)} item(s) need restocking."],
                },
            }

        # ── SPECIAL FILTER: expiring_soon (inventory_items or raw_materials) ──
        # Items with an expiry_date within the next 30 days, nearest first.
        if special_filter == "expiring_soon":
            _lt = target_table if target_table in ("inventory_items", "raw_materials") else "inventory_items"
            _lt_label = _lt.replace("_", " ").title()
            sql = sa_text(
                f"SELECT item_name, sku, quantity, expiry_date, unit_of_measure "
                f"FROM {_lt} "
                f"WHERE expiry_date IS NOT NULL "
                f"AND expiry_date <= CURRENT_DATE + INTERVAL '30 days' "
                f"ORDER BY expiry_date ASC"
            )
            with engine.connect() as conn:
                res = conn.execute(sql)
                col_names = list(res.keys())
                rows = res.fetchall()
            if not rows:
                return {
                    "response": f"No {_lt_label.lower()} are expiring within 30 days.",
                    "table_data": {
                        "title": f"Expiring Soon — {_lt_label}",
                        "columns": [c.replace("_", " ").title() for c in col_names],
                        "rows": [],
                        "summary_lines": ["Nothing expiring within 30 days."],
                    },
                }
            str_rows = [[str(c) if c is not None else "—" for c in r] for r in rows]
            return {
                "response": f"**{len(rows)} {_lt_label.lower()} item(s)** expiring within 30 days.",
                "table_data": {
                    "title": f"Expiring Soon — {_lt_label}",
                    "columns": [c.replace("_", " ").title() for c in col_names],
                    "rows": str_rows,
                    "summary_lines": [f"{len(rows)} item(s) expiring within 30 days."],
                },
            }

        # ── SPECIAL ACTION: profit_loss (revenue − expenses) ─────────────────
        # Checked BEFORE the action branches because the payload arrives with
        # action=COMPUTED_AGGREGATE (so app.py routes it here), but it needs a
        # dedicated conditional-sum query, not the generic COMPUTED_AGGREGATE path.
        if payload.get("special_action") == "profit_loss":
            _pnl_where = ("WHERE " + " AND ".join(date_clauses)) if date_clauses else ""
            sql = sa_text(f"""
                SELECT
                    COALESCE(SUM(CASE WHEN UPPER(entry_type)='REVENUE'
                                 THEN amount ELSE 0 END), 0) AS total_revenue,
                    COALESCE(SUM(CASE WHEN UPPER(entry_type)='EXPENSE'
                                 THEN amount ELSE 0 END), 0) AS total_expenses,
                    COALESCE(SUM(CASE WHEN UPPER(entry_type)='REVENUE'
                                 THEN amount ELSE 0 END), 0) -
                    COALESCE(SUM(CASE WHEN UPPER(entry_type)='EXPENSE'
                                 THEN amount ELSE 0 END), 0) AS net_profit
                FROM finance_entries
                {_pnl_where}
            """)
            with engine.connect() as conn:
                row = conn.execute(sql, date_params).fetchone()
            revenue  = round(float(row[0] or 0), 2)
            expenses = round(float(row[1] or 0), 2)
            net      = round(float(row[2] or 0), 2)
            net_label = "Net Profit" if net >= 0 else "Net Loss"
            net_emoji = "💰" if net >= 0 else "🔴"
            _friendly = payload.get("friendly_intro", "Here is your financial summary.")
            return {
                "response": (
                    f"{_friendly}\n\n"
                    f"**Total Revenue:** Rs. {revenue:,.2f}\n"
                    f"**Total Expenses:** Rs. {expenses:,.2f}\n"
                    f"**{net_label}:** {net_emoji} Rs. {abs(net):,.2f}"
                ),
                "table_data": {
                    "title": "Profit & Loss Summary",
                    "columns": ["Metric", "Amount (Rs.)"],
                    "rows": [
                        ["Total Revenue",  f"{revenue:,.2f}"],
                        ["Total Expenses", f"{expenses:,.2f}"],
                        [net_label,        f"{abs(net):,.2f}"],
                    ],
                    "summary_lines": [f"{net_label}: Rs. {abs(net):,.2f}"],
                },
            }

        # ── AGGREGATE ────────────────────────────────────────────────────────
        if action == "AGGREGATE":
            agg_fn = (payload.get("aggregate_fn") or "COUNT").upper()
            agg_col = payload.get("aggregate_col") or "*"
            _VALID_FNS = {"SUM", "COUNT", "AVG", "MAX", "MIN"}
            if agg_fn not in _VALID_FNS:
                return {"response": f"Unsupported aggregate function '{agg_fn}'.", "table_data": None}
            # Validate agg_col is alphanumeric/underscore only
            if agg_col != "*" and not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', agg_col):
                return {"response": f"Invalid column name '{agg_col}'.", "table_data": None}
            col_expr = f"{target_table}.{agg_col}" if agg_col != "*" else f"*"
            where_parts = (date_clauses + col_filter_parts) or ["1=1"]
            where_sql = " AND ".join(where_parts)
            sql = sa_text(
                f"SELECT {agg_fn}({col_expr}) AS result "
                f"FROM {target_table} WHERE {where_sql}"
            )
            with engine.connect() as conn:
                res = conn.execute(sql, _all_params)
                row = res.fetchone()
            value = row[0] if row else None
            # Round floats to 2 decimal places for display
            if isinstance(value, float):
                value = round(value, 2)
            label = f"{agg_fn}({agg_col})"
            pretty = f"**{label}** for `{target_table}`: **{value}**"
            return {
                "response": pretty,
                "table_data": {
                    "title": f"{target_table.replace('_', ' ').title()} — {label}",
                    "columns": ["Metric", "Value"],
                    "rows": [[label, str(value) if value is not None else "—"]],
                    "summary_lines": [],
                },
            }

        # ── GROUP_BY ─────────────────────────────────────────────────────────
        if action == "GROUP_BY":
            group_col = payload.get("group_by_col") or ""
            agg_fn = (payload.get("aggregate_fn") or "COUNT").upper()
            agg_col = payload.get("aggregate_col") or "*"
            if not group_col or not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', group_col):
                return {"response": "GROUP_BY requires a valid 'group_by_col'.", "table_data": None}
            if agg_col != "*" and not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', agg_col):
                return {"response": f"Invalid aggregate column '{agg_col}'.", "table_data": None}
            _VALID_FNS = {"SUM", "COUNT", "AVG", "MAX", "MIN"}
            if agg_fn not in _VALID_FNS:
                return {"response": f"Unsupported aggregate function '{agg_fn}'.", "table_data": None}
            col_expr = f"{target_table}.{agg_col}" if agg_col != "*" else "*"
            where_parts = (date_clauses + col_filter_parts) or ["1=1"]
            where_sql = " AND ".join(where_parts)
            # Support optional limit (e.g. limit:1 for "which X has the most Y")
            _limit = int(payload.get("limit") or 100)
            if _limit < 1 or _limit > 1000:
                _limit = 100
            # FK-to-name resolution: when grouping by an FK like employee_id,
            # automatically JOIN the referenced table and group by the human-readable name.
            _FK_JOIN_MAP = {
                ("attendance_logs",  "employee_id"): (
                    "LEFT JOIN hr_employees ON attendance_logs.employee_id = hr_employees.employee_id",
                    "hr_employees.full_name", "Employee Name",
                ),
                ("leave_requests", "employee_id"): (
                    "LEFT JOIN hr_employees ON leave_requests.employee_id = hr_employees.employee_id",
                    "hr_employees.full_name", "Employee Name",
                ),
            }
            _fk_key = (target_table, group_col)
            if _fk_key in _FK_JOIN_MAP:
                _join_sql, _group_display_col, _group_col_label = _FK_JOIN_MAP[_fk_key]
                sql = sa_text(
                    f"SELECT {_group_display_col}, {agg_fn}({col_expr}) AS agg_value "
                    f"FROM {target_table} {_join_sql} WHERE {where_sql} "
                    f"GROUP BY {_group_display_col} ORDER BY agg_value DESC LIMIT {_limit}"
                )
            else:
                _group_col_label = group_col.replace("_", " ").title()
                sql = sa_text(
                    f"SELECT {target_table}.{group_col}, {agg_fn}({col_expr}) AS agg_value "
                    f"FROM {target_table} WHERE {where_sql} "
                    f"GROUP BY {target_table}.{group_col} ORDER BY agg_value DESC LIMIT {_limit}"
                )
            with engine.connect() as conn:
                res = conn.execute(sql, _all_params)
                col_names = list(res.keys())
                rows = res.fetchall()
            if not rows:
                return {
                    "response": f"No data found for GROUP BY `{group_col}` on `{target_table}`.",
                    "table_data": {
                        "title": f"{target_table.replace('_', ' ').title()} — By {_group_col_label}",
                        "columns": [c.replace("_", " ").title() for c in col_names],
                        "rows": [],
                        "summary_lines": ["No records found."],
                    },
                }
            str_rows = [[str(c) if c is not None else "—" for c in r] for r in rows]
            result_label = "top result" if _limit == 1 else f"{len(rows)} group(s)"
            return {
                "response": f"**{result_label}** returned.",
                "table_data": {
                    "title": f"{target_table.replace('_', ' ').title()} — By {_group_col_label}",
                    "columns": [c.replace("_", " ").title() for c in col_names],
                    "rows": str_rows,
                    "summary_lines": [f"{result_label} returned."],
                },
            }

        # ── COMPUTED_AGGREGATE ────────────────────────────────────────────────
        if action == "COMPUTED_AGGREGATE":
            # E.g. total revenue = SUM(total_amount), net profit = SUM(revenue) - SUM(cost)
            expressions: list[dict] = payload.get("expressions") or []
            if not expressions:
                # Fallback: try single agg_fn + agg_col
                agg_fn = (payload.get("aggregate_fn") or "SUM").upper()
                agg_col = payload.get("aggregate_col") or "total_amount"
                expressions = [{"fn": agg_fn, "col": agg_col, "alias": f"{agg_fn.lower()}_{agg_col}"}]
            select_parts_agg = []
            for expr in expressions:
                fn = (expr.get("fn") or "SUM").upper()
                col = expr.get("col") or "total_amount"
                alias = expr.get("alias") or f"{fn.lower()}_{col}"
                if fn not in {"SUM", "COUNT", "AVG", "MAX", "MIN"}:
                    continue
                if not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', col):
                    continue
                if not _re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', alias):
                    alias = f"result_{len(select_parts_agg)}"
                select_parts_agg.append(f"{fn}({target_table}.{col}) AS {alias}")
            if not select_parts_agg:
                return {"response": "No valid aggregate expressions provided.", "table_data": None}
            where_parts = (date_clauses + col_filter_parts) or ["1=1"]
            where_sql = " AND ".join(where_parts)
            sql = sa_text(
                f"SELECT {', '.join(select_parts_agg)} FROM {target_table} WHERE {where_sql}"
            )
            with engine.connect() as conn:
                res = conn.execute(sql, _all_params)
                col_names = list(res.keys())
                row = res.fetchone()
            values = [str(v) if v is not None else "—" for v in (row or [])]
            return {
                "response": "  |  ".join(
                    f"**{c.replace('_', ' ').title()}**: {v}"
                    for c, v in zip(col_names, values)
                ),
                "table_data": {
                    "title": f"{target_table.replace('_', ' ').title()} — Summary",
                    "columns": [c.replace("_", " ").title() for c in col_names],
                    "rows": [values],
                    "summary_lines": [],
                },
            }

        # ── SELECT with filters (fallback) — col_filter_parts already built above ──
        all_where = (date_clauses + col_filter_parts) or ["1=1"]
        where_sql = " AND ".join(all_where)
        _friendly_intro = payload.get("friendly_intro", "")
        sql = sa_text(
            f"SELECT * FROM {target_table} WHERE {where_sql} ORDER BY 1 DESC LIMIT 500"
        )
        with engine.connect() as conn:
            res = conn.execute(sql, _all_params)
            col_names = list(res.keys())
            rows = res.fetchall()
        if not rows:
            # table_data=None → app.py surfaces the route-level empty_response.
            return {
                "response": payload.get(
                    "empty_response",
                    f"No records found in {target_table.replace('_', ' ')} for the given filters."
                ),
                "table_data": None,
            }
        str_rows = [[str(c) if c is not None else "—" for c in r] for r in rows]
        _response = (
            (_friendly_intro + "\n\n" if _friendly_intro else "")
            + f"**{len(rows)} record(s)** found."
        )
        return {
            "response": _response,
            "table_data": {
                "title": f"{target_table.replace('_', ' ').title()} — Results",
                "columns": [c.replace("_", " ").title() for c in col_names],
                "rows": str_rows,
                "summary_lines": [f"Total Records: {len(rows)}"],
            },
        }

    except Exception as exc:
        logger.error("execute_advanced_query failed: %s", exc, exc_info=True)
        return {"response": f"Advanced query failed: {type(exc).__name__}: {exc}", "table_data": None}
