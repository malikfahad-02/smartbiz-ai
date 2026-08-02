"""
database_agent.py — Agentic Multi-Module Database Router for SmartBiz AI.

Architecture:
    1. SQLModel schema definitions for all four ERP domains (Inventory, Sales,
       Finance, HR) — typed, validated, ORM-backed.
    2. A dynamic schema router that selects only the relevant domain schemas
       based on keyword heuristics so the LLM context window is not bloated.
    3. An agent function (`generate_database_action`) that calls Qwen 2.5 Coder
       (7B Instruct) via the HuggingFace Serverless Inference API using the
       `openai` client, sanitises the raw output, and returns a typed JSON
       action payload for downstream HITL confirmation.

Hard constraints enforced:
    - Inference API:  `openai` package → HuggingFace router endpoint.
    - ORM:            `sqlmodel` exclusively. ZERO raw SQL. ZERO cursor.execute().
    - Database:       PostgreSQL via `postgresql+psycopg2://`.
    - Error handling: `json.JSONDecodeError` AND `openai.APITimeoutError` caught
                      around every LLM call; raw output sanitised before parsing.

Author : SmartBiz AI Team
Version: 1.0.0
"""

from __future__ import annotations

# ──────────────────────────────────────────────────────────────────────────────
# Standard library
# ──────────────────────────────────────────────────────────────────────────────
import json
import logging
import os
from datetime import date as DateType, datetime, timedelta
from tz_utils import local_now
from typing import Any, ClassVar, Dict, List, Optional

from unit_constants import DEFAULT_UNIT

# Load .env file into os.environ (no-op if python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────────────────────
# Third-party — ORM layer
# ──────────────────────────────────────────────────────────────────────────────
from sqlmodel import Field, Session, SQLModel, create_engine, select, col
from sqlalchemy import UniqueConstraint, CheckConstraint, Column
from sqlalchemy.dialects.postgresql import JSONB

# ──────────────────────────────────────────────────────────────────────────────
# Third-party — LLM inference client
# ──────────────────────────────────────────────────────────────────────────────
from openai import OpenAI
import bcrypt
import openai  # needed for openai.APITimeoutError

# ──────────────────────────────────────────────────────────────────────────────
# Logging setup — all failures are logged, never silently swallowed
# ──────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


# ═══════════════════════════════════════════════════════════════════════════════
# §1  SQLModel Schema Definitions
# ═══════════════════════════════════════════════════════════════════════════════
# Each class maps 1-to-1 with a PostgreSQL table.  `table=True` tells SQLModel
# to emit DDL.  Optional fields use `Optional[T]` to allow NULL in the DB.
# Primary key fields use `default=None` so SQLModel lets Postgres auto-generate.
# ═══════════════════════════════════════════════════════════════════════════════


class InventoryItem(SQLModel, table=True):
    """Inventory domain — tracks stock levels, unit costs, and batch lifecycle."""

    __tablename__: ClassVar[str] = "inventory_items"  # type: ignore[assignment]  # explicit table name avoids surprises
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="ck_inventory_items_quantity_non_negative"),
        CheckConstraint("unit_cost >= 0", name="ck_inventory_items_unit_cost_non_negative"),
        CheckConstraint("reorder_level >= 0", name="ck_inventory_items_reorder_level_non_negative"),
    )

    item_id: Optional[int] = Field(default=None, primary_key=True)
    item_name: str = Field(index=True)
    # NOTE: sku is no longer unique= True — multiple batches of the same item
    # can coexist as separate rows with different batch_numbers.
    # In production, run an Alembic migration to DROP the old unique constraint
    # on sku before calling create_all, e.g.:
    #   op.drop_constraint("inventory_items_sku_key", "inventory_items")
    sku: str = Field(index=True)
    quantity: int = Field(default=0)
    unit_cost: float = Field(default=0.0)
    reorder_level: int = Field(default=10)
    # Unit of measure — "pcs", "kg", "m", "L", "m²", … (see unit_constants.VALID_UNITS)
    unit_of_measure: str = Field(default=DEFAULT_UNIT)

    # NEW — Batch tracking for FMCG lifecycle management
    batch_number: Optional[str] = Field(default=None, index=True)
    expiry_date: Optional[DateType] = Field(default=None)

    # Selling price — set automatically after batch completion via cost formula
    selling_price: Optional[float] = Field(default=None)

    # Cost of goods (computed at batch FINISHED time from ProductCostConfig)
    cost_of_goods_sold: Optional[float] = Field(default=None)

    # Profit margin percentage for dashboard display
    profit_margin_pct: Optional[float] = Field(default=None)

    # created_at — used as FIFO fallback sort key when expiry_date is equal
    created_at: Optional[datetime] = Field(default_factory=local_now)


class RawMaterial(SQLModel, table=True):
    """Raw-material inventory — structurally parallel to InventoryItem, NOT a filtered
    view of it. Raw materials are consumed by the Production module (BOM → FINISHED
    automation) and are never sold directly.

    SHARED fields mirror InventoryItem EXACTLY (same names + types) so the shared
    FIFO/upsert helpers in database_execution.py work across both tables via a simple
    target_table switch. In particular:
      • quantity is int (not float) — keeps the int-based FIFO logic identical.
      • sku is indexed but NOT unique — multiple batches of one material coexist as
        separate rows (different batch_number), exactly like InventoryItem, which the
        Production FINISHED automation relies on (sum-across-batches then FIFO deduct).
      • created_at uses default_factory=local_now, matching every other table here.
    The three EXTRA fields below exist only on raw materials and are nullable so
    chat-driven creation stays fast (full detail editable later in the UI).
    """

    __tablename__: ClassVar[str] = "raw_materials"  # type: ignore[assignment]

    item_id: Optional[int] = Field(default=None, primary_key=True)
    item_name: str = Field(index=True)
    sku: str = Field(index=True)
    quantity: int = Field(default=0)
    unit_cost: float = Field(default=0.0)
    reorder_level: int = Field(default=10)
    # Unit of measure — mirrors InventoryItem (see unit_constants.VALID_UNITS).
    unit_of_measure: str = Field(default=DEFAULT_UNIT)
    batch_number: Optional[str] = Field(default=None, index=True)
    expiry_date: Optional[DateType] = Field(default=None)

    # Fields unique to raw materials (not present on InventoryItem).
    supplier: Optional[str] = Field(default=None)
    lead_time_days: Optional[int] = Field(default=None)
    material_grade: Optional[str] = Field(default=None)

    created_at: Optional[datetime] = Field(default_factory=local_now)


class SaleRecord(SQLModel, table=True):
    """Sales domain — individual sale transactions."""

    __tablename__: ClassVar[str] = "sale_records"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint("quantity_sold > 0", name="ck_sale_records_quantity_sold_positive"),
        CheckConstraint("unit_price >= 0", name="ck_sale_records_unit_price_non_negative"),
        CheckConstraint("discount_applied >= 0", name="ck_sale_records_discount_non_negative"),
        CheckConstraint("tax_rate >= 0 AND tax_rate <= 100", name="ck_sale_records_tax_rate_range"),
    )

    sale_id: Optional[int] = Field(default=None, primary_key=True)
    item_id: Optional[int] = Field(default=None, foreign_key="inventory_items.item_id")
    item_name: Optional[str] = Field(default=None)
    customer_name: Optional[str] = Field(default=None)
    customer_id: Optional[int] = Field(default=None, foreign_key="customers.id")
    quantity_sold: int = Field(default=1)
    # Unit of measure — inherited from the inventory row sold (see unit_constants).
    unit_of_measure: str = Field(default=DEFAULT_UNIT)
    unit_price: Optional[float] = Field(default=0.0)
    sale_price: float = Field(default=0.0)  # kept for backward compatibility
    sale_date: datetime = Field(default_factory=local_now)
    subtotal: Optional[float] = Field(default=None)
    discount_applied: Optional[float] = Field(default=0.0)
    tax_rate: Optional[float] = Field(default=0.0)
    tax_amount: Optional[float] = Field(default=None)
    grand_total: Optional[float] = Field(default=None)
    pdf_filename: Optional[str] = Field(default=None)

    # Cost price at time of sale — snapshot from inventory_items.cost_of_goods_sold
    cost_price: Optional[float] = Field(default=None)

    # Profit on this sale = grand_total - (cost_price * quantity_sold)
    profit_amount: Optional[float] = Field(default=None)


class FinanceEntry(SQLModel, table=True):
    """Finance domain — income / expense ledger entries."""

    __tablename__: ClassVar[str] = "finance_entries"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "entry_type IN ('REVENUE', 'EXPENSE')",
            name="ck_finance_entries_entry_type",
        ),
        CheckConstraint("amount >= 0", name="ck_finance_entries_amount_non_negative"),
    )

    entry_id: Optional[int] = Field(default=None, primary_key=True)
    entry_type: str  # "REVENUE" | "EXPENSE"
    amount: float = Field(default=0.0)
    expense_category: Optional[str] = Field(default=None, index=True)
    description: Optional[str] = None
    entry_date: datetime = Field(default_factory=local_now)
    created_at: datetime = Field(default_factory=local_now, index=True)


class HREmployee(SQLModel, table=True):
    """HR domain — employee master records."""

    __tablename__: ClassVar[str] = "hr_employees"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint("salary >= 0", name="ck_hr_employees_salary_non_negative"),
        CheckConstraint(
            "base_salary IS NULL OR base_salary >= 0",
            name="ck_hr_employees_base_salary_non_negative",
        ),
    )

    employee_id: Optional[int] = Field(default=None, primary_key=True)
    full_name: str
    department: Optional[str] = None
    salary: float = Field(default=0.0)
    base_salary: Optional[float] = Field(default=None)
    email: Optional[str] = Field(default=None)
    phone: Optional[str] = Field(default=None)
    address: Optional[str] = Field(default=None)
    employee_code: Optional[str] = Field(default=None)
    is_active: bool = Field(default=True, index=True)
    joining_date: datetime = Field(default_factory=local_now)


class AttendanceLog(SQLModel, table=True):
    """HR domain — attendance records used for payroll deductions."""

    __tablename__: ClassVar[str] = "attendance_logs"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "status IN ('Present', 'Absent', 'Late', 'Leave')",
            name="ck_attendance_logs_status",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="hr_employees.employee_id", index=True)
    date: DateType = Field(index=True)
    status: str = Field(default="Present")
    created_at: datetime = Field(default_factory=local_now)


class LeaveRequest(SQLModel, table=True):
    """HR domain — leave requests used for payroll deductions."""

    __tablename__: ClassVar[str] = "leave_requests"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "status IN ('Pending', 'Approved', 'Rejected')",
            name="ck_leave_requests_status",
        ),
        CheckConstraint(
            "end_date >= start_date",
            name="ck_leave_requests_dates",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="hr_employees.employee_id", index=True)
    start_date: DateType
    end_date: DateType
    reason: Optional[str] = Field(default=None)
    is_paid_leave: bool = Field(default=False)
    status: str = Field(default="Pending")
    created_at: datetime = Field(default_factory=local_now)


# ═══════════════════════════════════════════════════════════════════════════════

class User(SQLModel, table=True):
    """Authentication — user accounts with RBAC and admin approval."""

    __tablename__: ClassVar[str] = "users"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "role IN ('Admin', 'Manager', 'Cashier', 'Accountant')",
            name="ck_users_role",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    contact_number: Optional[str] = None
    email: str = Field(index=True, unique=True)
    hashed_password: str
    department: str = Field(default="Pending")
    # RBAC role. Allowed: "Admin", "Manager", "Cashier", "Accountant".
    # Default "Cashier" is the least-privilege safe default.
    role: str = Field(default="Cashier", index=True)
    is_approved: bool = Field(default=False)
    created_at: datetime = Field(default_factory=local_now)


# ── Password hashing ─────────────────────────────────────────────────────────
def get_password_hash(password: str) -> str:
    """Return a bcrypt hash of the plain-text password."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against a bcrypt hash."""
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))

class Customer(SQLModel, table=True):
    """CRM domain â customer master records for sales invoicing."""

    __tablename__: ClassVar[str] = "customers"  # type: ignore[assignment]

    id: Optional[int] = Field(default=None, primary_key=True)
    full_name: str = Field(index=True)
    email: Optional[str] = Field(default=None)
    phone: Optional[str] = Field(default=None)
    address: Optional[str] = Field(default=None)
    company_name: Optional[str] = Field(default=None)
    notes: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=local_now)


# ═══════════════════════════════════════════════════════════════════════════════
# §1b  Chat History Model — persistent chat with 2-day TTL
# ═══════════════════════════════════════════════════════════════════════════════

class ChatMessage(SQLModel, table=True):
    """Persistent chat message for conversation history with automatic TTL."""

    __tablename__: ClassVar[str] = "chat_messages"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant')",
            name="ck_chat_messages_role",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(default="default_user", index=True)
    role: str  # "user" or "assistant"
    content: str
    created_at: datetime = Field(default_factory=local_now)


def save_chat_message(session_id: str, role: str, content: str, db_session: Session) -> ChatMessage:
    """Persist a single chat message. Caller is responsible for commit.

    Returns the saved ChatMessage so callers can read its DB id (populated by the
    flush below) — e.g. to link an AI-feedback flag to a specific assistant turn.
    """
    msg = ChatMessage(session_id=session_id, role=role, content=content)
    db_session.add(msg)
    # Flush so the PK is populated, but do NOT commit — caller owns the transaction.
    db_session.flush()
    return msg


def get_recent_chat_history(session_id: str, db_session: Session) -> list:
    """Return chat messages from the last 48 hours, oldest first."""
    cutoff = local_now() - timedelta(hours=48)
    results = db_session.exec(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .where(ChatMessage.created_at >= cutoff)
        .order_by(col(ChatMessage.created_at))  # type: ignore[arg-type]
    ).all()
    return [{"role": r.role, "content": r.content, "created_at": r.created_at.isoformat()} for r in results]


def cleanup_old_chats(db_session: Session) -> None:
    """Delete chat messages older than 48 hours."""
    cutoff = local_now() - timedelta(hours=48)
    old_msgs = db_session.exec(
        select(ChatMessage).where(ChatMessage.created_at < cutoff)
    ).all()
    for msg in old_msgs:
        db_session.delete(msg)
    db_session.commit()


# ═══════════════════════════════════════════════════════════════════════════════
# §1d  Audit Trail — immutable, append-only log of financial / inventory / HR writes
# ═══════════════════════════════════════════════════════════════════════════════

class AuditLog(SQLModel, table=True):
    """Immutable audit trail for all financial and HR operations.

    Every write that touches money, inventory, or HR appends one row here.
    Rows are NEVER updated or deleted — this table is append-only by design.
    The before_state and after_state columns capture the full row snapshot
    as JSONB so any discrepancy can be reconstructed exactly.
    """

    __tablename__: ClassVar[str] = "audit_log"  # type: ignore[assignment]

    id:           Optional[int]  = Field(default=None, primary_key=True)
    user_id:      Optional[int]  = Field(default=None)      # FK to users.id (soft ref — no FK constraint so audit survives user deletion)
    user_name:    Optional[str]  = Field(default=None)      # denormalized at write time
    action:       str                                        # see AuditAction constants below
    module:       str            = Field(default="system")  # 'inventory', 'sales', 'finance', 'hr', 'production', 'scm'
    target_table: Optional[str]  = Field(default=None)      # actual DB table name
    target_id:    Optional[int]  = Field(default=None)      # PK of the affected row
    description:  Optional[str]  = Field(default=None)      # human-readable summary
    before_state: Optional[dict] = Field(default=None, sa_column=Column(JSONB))
    after_state:  Optional[dict] = Field(default=None, sa_column=Column(JSONB))
    ip_address:   Optional[str]  = Field(default=None)
    created_at:   datetime       = Field(default_factory=local_now)


class AuditAction:
    """Canonical action names used in audit_log.action column.
    Never use raw strings — always reference these constants."""
    # Inventory
    INVENTORY_ADD           = "INVENTORY_ADD"
    INVENTORY_UPDATE        = "INVENTORY_UPDATE"
    INVENTORY_DEDUCT_FIFO   = "INVENTORY_DEDUCT_FIFO"
    INVENTORY_DELETE        = "INVENTORY_DELETE"
    # Sales
    SALE_RECORDED           = "SALE_RECORDED"
    # Finance
    FINANCE_ENTRY_CREATED   = "FINANCE_ENTRY_CREATED"
    # HR
    EMPLOYEE_CREATED        = "EMPLOYEE_CREATED"
    EMPLOYEE_UPDATED        = "EMPLOYEE_UPDATED"
    EMPLOYEE_DEACTIVATED    = "EMPLOYEE_DEACTIVATED"
    ATTENDANCE_MARKED       = "ATTENDANCE_MARKED"
    LEAVE_REQUESTED         = "LEAVE_REQUESTED"
    LEAVE_STATUS_CHANGED    = "LEAVE_STATUS_CHANGED"
    PAYROLL_RUN             = "PAYROLL_RUN"
    # Production
    BATCH_CREATED           = "BATCH_CREATED"
    BATCH_STATUS_CHANGED    = "BATCH_STATUS_CHANGED"
    BATCH_FINISHED          = "BATCH_FINISHED"
    # Supply Chain
    VENDOR_CREATED          = "VENDOR_CREATED"
    VENDOR_UPDATED          = "VENDOR_UPDATED"
    PO_CREATED              = "PO_CREATED"
    PO_STATUS_CHANGED       = "PO_STATUS_CHANGED"
    PO_RECEIVED             = "PO_RECEIVED"
    # Auth
    USER_APPROVED           = "USER_APPROVED"
    USER_CREATED            = "USER_CREATED"


# ═══════════════════════════════════════════════════════════════════════════════
# §1c  Production / Manufacturing Domain — Bill of Materials + Production Batches
# ═══════════════════════════════════════════════════════════════════════════════

class BOMItem(SQLModel, table=True):
    """Bill of Materials — one row defines a raw material required to build one unit
    of a finished product.

    NOTE: finished_product_sku / raw_material_sku are plain indexed columns, NOT
    database foreign keys. `inventory_items.sku` is non-unique (multiple batches of
    the same item coexist with different batch_numbers), so a SQL FK to it is not
    possible. SKU existence is validated in production_service at write time.
    """

    __tablename__: ClassVar[str] = "bom_items"  # type: ignore[assignment]
    __table_args__ = (
        UniqueConstraint("finished_product_sku", "raw_material_sku"),
        CheckConstraint(
            "quantity_per_unit > 0",
            name="ck_bom_items_quantity_per_unit_positive",
        ),
    )

    bom_id: Optional[int] = Field(default=None, primary_key=True)
    finished_product_sku: str = Field(index=True)
    raw_material_sku: str = Field(index=True)
    quantity_per_unit: float
    # The unit that quantity_per_unit is expressed in — e.g. 2.5 kg of steel per
    # chair ⇒ unit_of_measure = "kg" (see unit_constants.VALID_UNITS).
    unit_of_measure: str = Field(default=DEFAULT_UNIT)
    created_at: Optional[datetime] = Field(default_factory=local_now)


class UniversalCostConfig(SQLModel, table=True):
    """
    Single-row global default cost config (config_id = 1). Applied to any product
    that has no ProductCostConfig row. Overridden per-product / per-batch by
    ProductCostConfig. Seeded with one default row in init_db().
    """

    __tablename__: ClassVar[str] = "universal_cost_config"  # type: ignore[assignment]

    config_id: Optional[int] = Field(default=None, primary_key=True)

    # Cost components per unit (Rs.)
    direct_labor_per_unit: float = Field(default=0.0)
    moh_per_unit: float = Field(default=0.0)      # Manufacturing Overhead
    sga_per_unit: float = Field(default=0.0)      # SG&A
    logistics_per_unit: float = Field(default=0.0)

    # Default target profit margin %
    target_margin_pct: float = Field(default=30.0)

    updated_at: Optional[datetime] = Field(default_factory=local_now)
    updated_by_name: Optional[str] = Field(default=None)


class ProductCostConfig(SQLModel, table=True):
    """
    Cost configuration per finished product SKU.
    Defines how total unit cost is calculated when a batch is FINISHED.

    Cost formula:
      total_unit_cost = direct_material_cost (computed from BOM)
                      + direct_labor_per_unit
                      + moh_per_unit
                      + sga_per_unit
                      + logistics_per_unit

    selling_price_formula:
      selling_price = total_unit_cost * (1 + target_margin_pct / 100)
    """

    __tablename__: ClassVar[str] = "product_cost_configs"  # type: ignore[assignment]

    config_id: Optional[int] = Field(default=None, primary_key=True)

    # The finished product this config applies to. NOT unique: one product-level row
    # (batch_id NULL) may coexist with per-batch override rows (batch_id set).
    product_sku: str = Field(index=True)
    product_name: str

    # If set, this config is a one-time override for a single batch. If None, it is
    # the product-level config used by all batches of this product.
    batch_id: Optional[int] = Field(default=None, index=True)

    # Direct Labor (DL) — wages per unit produced (Rs.)
    direct_labor_per_unit: float = Field(default=0.0)

    # Manufacturing Overhead (MOH) — factory rent, equipment, utilities per unit
    moh_per_unit: float = Field(default=0.0)

    # Selling General & Administrative (SG&A) — marketing, admin per unit
    sga_per_unit: float = Field(default=0.0)

    # Logistics & Fulfillment — packaging, shipping, warehousing per unit
    logistics_per_unit: float = Field(default=0.0)

    # Target profit margin percentage (e.g. 40 means 40% above total cost)
    target_margin_pct: float = Field(default=30.0)

    # Override: if set, use this fixed selling price instead of formula
    fixed_selling_price: Optional[float] = Field(default=None)

    created_at: Optional[datetime] = Field(default_factory=local_now)
    updated_at: Optional[datetime] = Field(default_factory=local_now)


class BatchCostBreakdown(SQLModel, table=True):
    """
    Actual cost record created when a production batch is marked FINISHED.
    One row per completed batch — immutable audit record.
    """

    __tablename__: ClassVar[str] = "batch_cost_breakdowns"  # type: ignore[assignment]

    breakdown_id: Optional[int] = Field(default=None, primary_key=True)
    batch_id: int = Field(foreign_key="production_batches.batch_id", index=True)
    product_sku: str = Field(index=True)
    product_name: str
    quantity_produced: int

    # Cost components (per unit)
    direct_material_cost_per_unit: float = Field(default=0.0)
    direct_labor_per_unit: float = Field(default=0.0)
    moh_per_unit: float = Field(default=0.0)
    sga_per_unit: float = Field(default=0.0)
    logistics_per_unit: float = Field(default=0.0)
    total_cost_per_unit: float = Field(default=0.0)

    # Totals for the whole batch
    total_batch_cost: float = Field(default=0.0)

    # Selling price set on inventory after this batch
    selling_price_set: float = Field(default=0.0)
    target_margin_pct: float = Field(default=0.0)

    # Which config layer supplied the numbers: "universal" | "product" | "batch"
    config_source: str = Field(default="universal")

    created_at: Optional[datetime] = Field(default_factory=local_now)


class ProductionBatch(SQLModel, table=True):
    """A single production run — an order to build a quantity of a finished product,
    tracked through the lifecycle PENDING → ASSEMBLING → QC → FINISHED.

    product_name / assigned_to_name / created_by_name are denormalised copies stored
    at creation time so the batch-list endpoint avoids JOINs on every read.
    product_sku is validated against inventory_items in production_service (no SQL FK,
    same non-unique-sku reason as BOMItem).
    """

    __tablename__: ClassVar[str] = "production_batches"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING','ASSEMBLING','QC','FINISHED')",
            name="ck_production_batches_status",
        ),
    )

    batch_id: Optional[int] = Field(default=None, primary_key=True)
    product_sku: str = Field(index=True)
    product_name: str
    quantity_to_produce: int
    # Unit of measure for the produced quantity (see unit_constants.VALID_UNITS).
    unit_of_measure: str = Field(default=DEFAULT_UNIT)
    assigned_to: Optional[int] = Field(default=None, foreign_key="hr_employees.employee_id")
    assigned_to_name: Optional[str] = Field(default=None)
    deadline: Optional[DateType] = Field(default=None)
    status: str = Field(default="PENDING", index=True)
    notes: Optional[str] = Field(default=None)
    created_by: Optional[int] = Field(default=None, foreign_key="users.id")
    created_by_name: Optional[str] = Field(default=None)
    created_at: Optional[datetime] = Field(default_factory=local_now)
    finished_at: Optional[datetime] = Field(default=None)


class Vendor(SQLModel, table=True):
    """Supply-chain vendor / supplier. Purchase orders reference a vendor; raw
    materials and inventory are restocked from received POs.
    """

    __tablename__: ClassVar[str] = "vendors"  # type: ignore[assignment]

    vendor_id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    contact_person: Optional[str] = Field(default=None)
    contact_email: Optional[str] = Field(default=None)
    contact_phone: Optional[str] = Field(default=None)
    lead_time_days: int = Field(default=7)
    address: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None)  # e.g. "Electronics", "Fabric"
    notes: Optional[str] = Field(default=None)
    is_active: bool = Field(default=True, index=True)
    is_default: bool = Field(default=False)  # default vendor for auto-reorder
    email_enabled: bool = Field(default=False)  # email reorder alerts (Brevo)
    whatsapp_number: Optional[str] = Field(default=None)  # legacy — WhatsApp channel retired
    whatsapp_enabled: bool = Field(default=False)  # legacy — kept for backfill, unused
    created_at: Optional[datetime] = Field(default_factory=local_now)


class PurchaseOrder(SQLModel, table=True):
    """A purchase order placed on a vendor to restock one item. Lifecycle:
    DRAFT → SENT → RECEIVED (or CANCELLED). The RECEIVED transition restocks the
    target table (inventory_items or raw_materials) and books a Procurement expense.

    vendor_name / item are denormalised so the PO list endpoint avoids JOINs.
    target_table records where the received stock goes; defaults to inventory_items.
    is_auto_generated marks POs created by the auto-reorder scheduler.
    """

    __tablename__: ClassVar[str] = "purchase_orders"  # type: ignore[assignment]
    __table_args__ = (
        CheckConstraint(
            "status IN ('DRAFT','SENT','RECEIVED','CANCELLED')",
            name="ck_purchase_orders_status",
        ),
    )

    po_id: Optional[int] = Field(default=None, primary_key=True)
    vendor_id: Optional[int] = Field(default=None, foreign_key="vendors.vendor_id", index=True)
    vendor_name: Optional[str] = Field(default=None)
    item_name: str = Field(index=True)
    sku: Optional[str] = Field(default=None)
    target_table: str = Field(default="inventory_items")  # inventory_items | raw_materials
    quantity: int = Field(default=0)
    unit_cost: float = Field(default=0.0)
    total_cost: float = Field(default=0.0)
    unit_of_measure: str = Field(default="pcs")
    status: str = Field(default="DRAFT", index=True)
    is_auto_generated: bool = Field(default=False, index=True)
    expected_date: Optional[DateType] = Field(default=None)
    notes: Optional[str] = Field(default=None)
    received_quantity: Optional[int] = Field(default=None)
    created_by: Optional[int] = Field(default=None, foreign_key="users.id")
    created_by_name: Optional[str] = Field(default=None)
    created_at: Optional[datetime] = Field(default_factory=local_now)
    received_at: Optional[datetime] = Field(default=None)

    # Email (Brevo) delivery tracking — set when a PO is advanced to SENT.
    email_sent: bool = Field(default=False)
    email_sent_at: Optional[datetime] = Field(default=None)
    email_error: Optional[str] = Field(default=None)

    # Legacy WhatsApp (WaSender) columns — channel retired, kept for backfill, unused.
    wa_message_sent: bool = Field(default=False)
    wa_message_id: Optional[str] = Field(default=None)
    wa_sent_at: Optional[datetime] = Field(default=None)
    wa_error: Optional[str] = Field(default=None)


# ═══════════════════════════════════════════════════════════════════════════════
# §1e  AI Feedback — append-only log of thumbs-down on AI chat responses
# ═══════════════════════════════════════════════════════════════════════════════

class AIFeedback(SQLModel, table=True):
    """Stores user feedback on AI responses. Every thumbs-down creates one row.

    This is the continuous improvement dataset — flagged queries reveal which
    intent classifications fail most often and which heuristics need work.
    Rows are NEVER deleted — this is an append-only improvement log.
    """
    __tablename__: ClassVar[str] = "ai_feedback"  # type: ignore[assignment]

    id:              Optional[int] = Field(default=None, primary_key=True)
    message_id:      Optional[int] = Field(default=None)
    # FK to chat_messages.id — soft ref (no hard FK so feedback survives message TTL cleanup)
    session_id:      Optional[str] = Field(default=None, index=True)
    user_id:         Optional[int] = Field(default=None, index=True)
    user_name:       Optional[str] = Field(default=None)
    user_query:      str            # the original user message
    ai_response:     Optional[str] = Field(default=None)  # the AI's response text
    intent_detected: Optional[str] = Field(default=None)  # read_db, modify_db, chat, etc.
    target_table:    Optional[str] = Field(default=None)  # which table it tried to query
    feedback_type:   str = Field(default="wrong_answer")
    # wrong_answer | wrong_table | hallucinated | not_understood | other
    user_comment:    Optional[str] = Field(default=None)  # optional free text
    created_at:      datetime = Field(default_factory=local_now)


# =============================================================================
# §2  Database Engine & Session Factory
# ═══════════════════════════════════════════════════════════════════════════════
# Connection string pulled from env vars with sensible local-dev defaults.
# `echo=False` in production; flip to True during debugging.
# ═══════════════════════════════════════════════════════════════════════════════

# Managed Postgres (Railway/Render/Heroku) hands out a "postgres://" URL, but
# SQLAlchemy needs the explicit "postgresql+psycopg2://" dialect — normalize here.
_RAW_DB_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:1234@localhost:5432/smartbiz_ai",
)
if _RAW_DB_URL.startswith("postgres://"):
    DATABASE_URL = _RAW_DB_URL.replace("postgres://", "postgresql+psycopg2://", 1)
elif _RAW_DB_URL.startswith("postgresql://") and "+psycopg2" not in _RAW_DB_URL:
    DATABASE_URL = _RAW_DB_URL.replace("postgresql://", "postgresql+psycopg2://", 1)
else:
    DATABASE_URL = _RAW_DB_URL

engine = create_engine(
    DATABASE_URL,
    echo=False,
    pool_size=10,         # maintain 10 persistent connections
    max_overflow=20,      # allow 20 extra temporary connections under load
    pool_timeout=30,      # wait up to 30s for a connection before raising
    pool_recycle=1800,    # recycle connections after 30 min (prevents stale conn)
    pool_pre_ping=True,   # verify connections are alive before using them — critical
                          # on Windows where idle PostgreSQL connections get dropped
    # TCP keepalives so idle cloud connections aren't silently dropped by the
    # provider's proxy (libpq params; only valid for a real PostgreSQL driver).
    connect_args={
        "connect_timeout": 10,
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 5,
    } if "postgresql" in DATABASE_URL else {},
)


def init_db() -> None:
    """Create all tables that don't already exist.  Safe to call repeatedly."""
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        # ── Unit of measure migrations ─────────────────────────────────────────
        # Additive + backward-compatible: Postgres backfills existing rows with the
        # DEFAULT ('pcs') on ADD COLUMN. No CHECK constraint — the valid unit list
        # may grow, and validation is handled at the app layer (unit_constants).
        for _uom_table in ("inventory_items", "raw_materials", "bom_items",
                           "sale_records", "production_batches"):
            conn.exec_driver_sql(
                f"ALTER TABLE {_uom_table} ADD COLUMN IF NOT EXISTS "
                f"unit_of_measure VARCHAR DEFAULT 'pcs'"
            )
            # Belt-and-suspenders for any pre-existing NULL/empty rows.
            conn.exec_driver_sql(
                f"UPDATE {_uom_table} SET unit_of_measure = 'pcs' "
                f"WHERE unit_of_measure IS NULL OR unit_of_measure = ''"
            )
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries ADD COLUMN IF NOT EXISTS expense_category VARCHAR"
        )
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries ADD COLUMN IF NOT EXISTS created_at TIMESTAMP"
        )
        conn.exec_driver_sql(
            "UPDATE finance_entries "
            "SET created_at = COALESCE(created_at, entry_date, NOW()) "
            "WHERE created_at IS NULL"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_finance_entries_expense_category "
            "ON finance_entries (expense_category)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_finance_entries_created_at "
            "ON finance_entries (created_at)"
        )
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS base_salary DOUBLE PRECISION"
        )
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE"
        )
        conn.exec_driver_sql(
            "UPDATE hr_employees "
            "SET base_salary = COALESCE(base_salary, salary, 0) "
            "WHERE base_salary IS NULL"
        )
        conn.exec_driver_sql(
            "UPDATE hr_employees SET is_active = COALESCE(is_active, TRUE) WHERE is_active IS NULL"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_hr_employees_is_active ON hr_employees (is_active)"
        )
        # ── Inventory: selling price + profit tracking ─────────────────────────
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD COLUMN IF NOT EXISTS "
            "selling_price DOUBLE PRECISION"
        )
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD COLUMN IF NOT EXISTS "
            "cost_of_goods_sold DOUBLE PRECISION"
        )
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD COLUMN IF NOT EXISTS "
            "profit_margin_pct DOUBLE PRECISION"
        )

        # ── Sale records: profit per sale ──────────────────────────────────────
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD COLUMN IF NOT EXISTS "
            "cost_price DOUBLE PRECISION"
        )
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD COLUMN IF NOT EXISTS "
            "profit_amount DOUBLE PRECISION"
        )

        # ── Cost config: universal defaults + per-batch overrides ──────────────
        # ProductCostConfig: allow per-batch rows (batch_id) and drop the old
        # product_sku UNIQUE constraint so multiple rows per product can coexist.
        conn.exec_driver_sql(
            "ALTER TABLE product_cost_configs ADD COLUMN IF NOT EXISTS batch_id INTEGER"
        )
        conn.exec_driver_sql(
            "ALTER TABLE product_cost_configs "
            "DROP CONSTRAINT IF EXISTS product_cost_configs_product_sku_key"
        )
        conn.exec_driver_sql(
            "ALTER TABLE product_cost_configs "
            "DROP CONSTRAINT IF EXISTS uq_product_cost_configs_product_sku"
        )
        # BatchCostBreakdown: record which config layer supplied the numbers.
        conn.exec_driver_sql(
            "ALTER TABLE batch_cost_breakdowns ADD COLUMN IF NOT EXISTS "
            "config_source VARCHAR DEFAULT 'universal'"
        )
        # Seed the single universal_cost_config row if the table is empty.
        conn.exec_driver_sql(
            "INSERT INTO universal_cost_config "
            "(config_id, direct_labor_per_unit, moh_per_unit, "
            "sga_per_unit, logistics_per_unit, target_margin_pct) "
            "VALUES (1, 0.0, 0.0, 0.0, 0.0, 30.0) "
            "ON CONFLICT (config_id) DO NOTHING"
        )

        # ── Vendors: WhatsApp ──────────────────────────────────────────────────
        conn.exec_driver_sql(
            "ALTER TABLE vendors ADD COLUMN IF NOT EXISTS "
            "whatsapp_number VARCHAR"
        )
        conn.exec_driver_sql(
            "ALTER TABLE vendors ADD COLUMN IF NOT EXISTS "
            "whatsapp_enabled BOOLEAN DEFAULT FALSE"
        )
        # Supply-chain (vendors / purchase_orders) indexes — create_all builds the
        # tables; these add the lookup indexes the SCM queries rely on.
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_vendors_name ON vendors (name)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_vendors_is_active ON vendors (is_active)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_purchase_orders_status ON purchase_orders (status)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_purchase_orders_vendor_id ON purchase_orders (vendor_id)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_purchase_orders_is_auto_generated "
            "ON purchase_orders (is_auto_generated)"
        )
        # ── SCM: additional vendor + PO fields (WaSender WhatsApp delivery tracking) ──
        conn.exec_driver_sql("ALTER TABLE vendors ADD COLUMN IF NOT EXISTS contact_person VARCHAR")
        conn.exec_driver_sql("ALTER TABLE vendors ADD COLUMN IF NOT EXISTS category VARCHAR")
        conn.exec_driver_sql("ALTER TABLE vendors ADD COLUMN IF NOT EXISTS is_default BOOLEAN DEFAULT FALSE")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS unit_of_measure VARCHAR DEFAULT 'pcs'")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS received_quantity INTEGER")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS created_by_name VARCHAR")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS wa_message_sent BOOLEAN DEFAULT FALSE")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS wa_message_id VARCHAR")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS wa_sent_at TIMESTAMP")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS wa_error VARCHAR")
        # ── Brevo email notification channel (replaces WhatsApp) ──────────────
        conn.exec_driver_sql("ALTER TABLE vendors ADD COLUMN IF NOT EXISTS email_enabled BOOLEAN DEFAULT FALSE")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS email_sent BOOLEAN DEFAULT FALSE")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS email_sent_at TIMESTAMP")
        conn.exec_driver_sql("ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS email_error VARCHAR")
        # ── HR employee contact/extended fields ───────────────────────────────
        conn.exec_driver_sql("ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS email VARCHAR")
        conn.exec_driver_sql("ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS phone VARCHAR")
        conn.exec_driver_sql("ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS address VARCHAR")
        conn.exec_driver_sql("ALTER TABLE hr_employees ADD COLUMN IF NOT EXISTS employee_code VARCHAR")
        # ── Customer notes ────────────────────────────────────────────────────
        conn.exec_driver_sql("ALTER TABLE customers ADD COLUMN IF NOT EXISTS notes VARCHAR")
        # AI feedback log — lookup indexes for the admin stats aggregations.
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ai_feedback_session_id ON ai_feedback (session_id)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ai_feedback_intent_detected ON ai_feedback (intent_detected)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ai_feedback_target_table ON ai_feedback (target_table)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ai_feedback_created_at ON ai_feedback (created_at)"
        )

        # ═══════════════════════════════════════════════════════════════════════
        # Data-integrity CHECK constraints on existing tables.
        # create_all() only applies __table_args__ to NEW tables, so for tables
        # that already exist these constraints must be added via ALTER TABLE.
        # SAFETY: every constraint is preceded by a data-repair UPDATE so the
        # ALTER never fails on pre-existing bad rows (a failure here would make
        # the server unbootable). Repairs ALWAYS run before the matching ALTER.
        # ═══════════════════════════════════════════════════════════════════════

        # ─── Data repair before constraint additions ─────────────────────────────
        # Repair finance_entries: fix any "Income" rows left from the old bug
        conn.exec_driver_sql(
            "UPDATE finance_entries SET entry_type = 'REVENUE' WHERE entry_type NOT IN ('REVENUE', 'EXPENSE')"
        )
        # Repair finance_entries: fix any negative amounts (set to absolute value)
        conn.exec_driver_sql(
            "UPDATE finance_entries SET amount = ABS(amount) WHERE amount < 0"
        )
        # Repair sale_records: fix any zero or negative quantity_sold
        conn.exec_driver_sql(
            "UPDATE sale_records SET quantity_sold = 1 WHERE quantity_sold <= 0"
        )
        # Repair sale_records: fix any negative prices or discounts
        conn.exec_driver_sql(
            "UPDATE sale_records SET unit_price = 0 WHERE unit_price < 0"
        )
        conn.exec_driver_sql(
            "UPDATE sale_records SET discount_applied = 0 WHERE discount_applied < 0"
        )
        conn.exec_driver_sql(
            "UPDATE sale_records SET tax_rate = 0 WHERE tax_rate < 0"
        )
        conn.exec_driver_sql(
            "UPDATE sale_records SET tax_rate = 100 WHERE tax_rate > 100"
        )
        # Repair inventory_items: fix any negative quantities or costs
        conn.exec_driver_sql(
            "UPDATE inventory_items SET quantity = 0 WHERE quantity < 0"
        )
        conn.exec_driver_sql(
            "UPDATE inventory_items SET unit_cost = 0 WHERE unit_cost < 0"
        )
        conn.exec_driver_sql(
            "UPDATE inventory_items SET reorder_level = 0 WHERE reorder_level < 0"
        )
        # Repair hr_employees: fix any negative salaries
        conn.exec_driver_sql(
            "UPDATE hr_employees SET salary = 0 WHERE salary < 0"
        )
        conn.exec_driver_sql(
            "UPDATE hr_employees SET base_salary = 0 WHERE base_salary IS NOT NULL AND base_salary < 0"
        )
        # Repair attendance_logs: fix any non-standard status values
        conn.exec_driver_sql(
            "UPDATE attendance_logs SET status = 'Present' "
            "WHERE status NOT IN ('Present', 'Absent', 'Late', 'Leave')"
        )
        # Repair leave_requests: fix any non-standard status values
        conn.exec_driver_sql(
            "UPDATE leave_requests SET status = 'Pending' "
            "WHERE status NOT IN ('Pending', 'Approved', 'Rejected')"
        )
        # Repair leave_requests: fix backwards date ranges
        conn.exec_driver_sql(
            "UPDATE leave_requests SET end_date = start_date WHERE end_date < start_date"
        )
        # Repair bom_items: fix any zero or negative quantity_per_unit
        conn.exec_driver_sql(
            "UPDATE bom_items SET quantity_per_unit = 1 WHERE quantity_per_unit <= 0"
        )
        # Repair chat_messages: fix any non-standard role values
        conn.exec_driver_sql(
            "UPDATE chat_messages SET role = 'user' WHERE role NOT IN ('user', 'assistant')"
        )

        # ─── Add constraints to existing tables (safe — data is clean above) ──────
        # finance_entries — entry_type enum
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries DROP CONSTRAINT IF EXISTS ck_finance_entries_entry_type"
        )
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries ADD CONSTRAINT ck_finance_entries_entry_type "
            "CHECK (entry_type IN ('REVENUE', 'EXPENSE'))"
        )
        # finance_entries — amount non-negative
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries DROP CONSTRAINT IF EXISTS ck_finance_entries_amount_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE finance_entries ADD CONSTRAINT ck_finance_entries_amount_non_negative "
            "CHECK (amount >= 0)"
        )
        # sale_records — quantity_sold positive
        conn.exec_driver_sql(
            "ALTER TABLE sale_records DROP CONSTRAINT IF EXISTS ck_sale_records_quantity_sold_positive"
        )
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD CONSTRAINT ck_sale_records_quantity_sold_positive "
            "CHECK (quantity_sold > 0)"
        )
        # sale_records — unit_price non-negative
        conn.exec_driver_sql(
            "ALTER TABLE sale_records DROP CONSTRAINT IF EXISTS ck_sale_records_unit_price_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD CONSTRAINT ck_sale_records_unit_price_non_negative "
            "CHECK (unit_price >= 0)"
        )
        # sale_records — discount non-negative
        conn.exec_driver_sql(
            "ALTER TABLE sale_records DROP CONSTRAINT IF EXISTS ck_sale_records_discount_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD CONSTRAINT ck_sale_records_discount_non_negative "
            "CHECK (discount_applied >= 0)"
        )
        # sale_records — tax_rate range
        conn.exec_driver_sql(
            "ALTER TABLE sale_records DROP CONSTRAINT IF EXISTS ck_sale_records_tax_rate_range"
        )
        conn.exec_driver_sql(
            "ALTER TABLE sale_records ADD CONSTRAINT ck_sale_records_tax_rate_range "
            "CHECK (tax_rate >= 0 AND tax_rate <= 100)"
        )
        # inventory_items — quantity non-negative
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items DROP CONSTRAINT IF EXISTS ck_inventory_items_quantity_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD CONSTRAINT ck_inventory_items_quantity_non_negative "
            "CHECK (quantity >= 0)"
        )
        # inventory_items — unit_cost non-negative
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items DROP CONSTRAINT IF EXISTS ck_inventory_items_unit_cost_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD CONSTRAINT ck_inventory_items_unit_cost_non_negative "
            "CHECK (unit_cost >= 0)"
        )
        # inventory_items — reorder_level non-negative
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items DROP CONSTRAINT IF EXISTS ck_inventory_items_reorder_level_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE inventory_items ADD CONSTRAINT ck_inventory_items_reorder_level_non_negative "
            "CHECK (reorder_level >= 0)"
        )
        # hr_employees — salary non-negative
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees DROP CONSTRAINT IF EXISTS ck_hr_employees_salary_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees ADD CONSTRAINT ck_hr_employees_salary_non_negative "
            "CHECK (salary >= 0)"
        )
        # hr_employees — base_salary non-negative (nullable)
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees DROP CONSTRAINT IF EXISTS ck_hr_employees_base_salary_non_negative"
        )
        conn.exec_driver_sql(
            "ALTER TABLE hr_employees ADD CONSTRAINT ck_hr_employees_base_salary_non_negative "
            "CHECK (base_salary IS NULL OR base_salary >= 0)"
        )
        # attendance_logs — status enum
        conn.exec_driver_sql(
            "ALTER TABLE attendance_logs DROP CONSTRAINT IF EXISTS ck_attendance_logs_status"
        )
        conn.exec_driver_sql(
            "ALTER TABLE attendance_logs ADD CONSTRAINT ck_attendance_logs_status "
            "CHECK (status IN ('Present', 'Absent', 'Late', 'Leave'))"
        )
        # leave_requests — status enum
        conn.exec_driver_sql(
            "ALTER TABLE leave_requests DROP CONSTRAINT IF EXISTS ck_leave_requests_status"
        )
        conn.exec_driver_sql(
            "ALTER TABLE leave_requests ADD CONSTRAINT ck_leave_requests_status "
            "CHECK (status IN ('Pending', 'Approved', 'Rejected'))"
        )
        # leave_requests — date range validity
        conn.exec_driver_sql(
            "ALTER TABLE leave_requests DROP CONSTRAINT IF EXISTS ck_leave_requests_dates"
        )
        conn.exec_driver_sql(
            "ALTER TABLE leave_requests ADD CONSTRAINT ck_leave_requests_dates "
            "CHECK (end_date >= start_date)"
        )
        # bom_items — quantity_per_unit positive
        conn.exec_driver_sql(
            "ALTER TABLE bom_items DROP CONSTRAINT IF EXISTS ck_bom_items_quantity_per_unit_positive"
        )
        conn.exec_driver_sql(
            "ALTER TABLE bom_items ADD CONSTRAINT ck_bom_items_quantity_per_unit_positive "
            "CHECK (quantity_per_unit > 0)"
        )
        # chat_messages — role enum
        conn.exec_driver_sql(
            "ALTER TABLE chat_messages DROP CONSTRAINT IF EXISTS ck_chat_messages_role"
        )
        conn.exec_driver_sql(
            "ALTER TABLE chat_messages ADD CONSTRAINT ck_chat_messages_role "
            "CHECK (role IN ('user', 'assistant'))"
        )

        # audit_log — indexes for fast filtering by action / user / table / time
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_audit_log_action ON audit_log (action)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_audit_log_user_id ON audit_log (user_id)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_audit_log_target_table ON audit_log (target_table)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_audit_log_created_at ON audit_log (created_at)"
        )

        # users.role — four-value RBAC column (safe for existing databases)
        conn.exec_driver_sql(
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS role VARCHAR DEFAULT 'Cashier'"
        )
        # Migrate existing data: Admin department → Admin role; all others keep Cashier.
        conn.exec_driver_sql(
            "UPDATE users SET role = 'Admin' WHERE department = 'Admin' AND role = 'Cashier'"
        )
        # Backfill any NULL roles to the safe default before the constraint is added.
        conn.exec_driver_sql(
            "UPDATE users SET role = 'Cashier' WHERE role IS NULL"
        )
        conn.exec_driver_sql(
            "ALTER TABLE users DROP CONSTRAINT IF EXISTS ck_users_role"
        )
        conn.exec_driver_sql(
            "ALTER TABLE users ADD CONSTRAINT ck_users_role "
            "CHECK (role IN ('Admin', 'Manager', 'Cashier', 'Accountant'))"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_users_role ON users (role)"
        )


def get_session() -> Session:
    """Return a new SQLModel session.  Caller is responsible for closing it,
    ideally via a context manager::

        with get_session() as session:
            session.add(obj)
            session.commit()
    """
    return Session(engine)


# ═══════════════════════════════════════════════════════════════════════════════
# §3  Schema Description Map (injected into LLM system prompt)
# ═══════════════════════════════════════════════════════════════════════════════
# Each value is a human-readable description of the domain's table schema.
# The LLM uses this text to decide which fields to populate in its JSON output.
# We keep these as plain strings (not introspected from SQLModel) so we have
# full control over what the LLM sees.
# ═══════════════════════════════════════════════════════════════════════════════

SCHEMA_DESCRIPTIONS: Dict[str, str] = {
    "inventory": (
        "Table: inventory_items\n"
        "Columns:\n"
        "  - item_id      (int, primary key, auto-generated)\n"
        "  - item_name    (str, required)\n"
        "  - sku          (str, required)\n"
        "  - quantity      (int, default 0)\n"
        "  - unit_cost     (float, default 0.0)\n"
        "  - reorder_level (int, default 10)\n"
        "  - unit_of_measure (str, default 'pcs')\n"
        "  - batch_number  (str, optional — batch or lot identifier)\n"
        "  - expiry_date   (date, optional — ISO format YYYY-MM-DD)\n"
        "  - created_at    (datetime, auto-generated)\n"
    ),
    "sales": (
        "Table: sale_records\n"
        "Columns:\n"
        "  - sale_id       (int, primary key, auto-generated)\n"
        "  - item_id       (int, foreign key → inventory_items.item_id)\n"
        "  - customer_name (str, required)\n"
        "  - quantity_sold  (int, default 1)\n"
        "  - unit_of_measure (str, default 'pcs')\n"
        "  - sale_price     (float, default 0.0)\n"
        "  - sale_date      (datetime, defaults to now)\n"
    ),
    "finance": (
        "Table: finance_entries\n"
        "Columns:\n"
        "  - entry_id   (int, primary key, auto-generated)\n"
        "  - entry_type (str, required — must be 'REVENUE' or 'EXPENSE')\n"
        "  - amount     (float, default 0.0)\n"
        "  - description(str, optional)\n"
        "  - entry_date (datetime, defaults to now)\n"
    ),
    "hr": (
        "Table: hr_employees\n"
        "Columns:\n"
        "  - employee_id  (int, primary key, auto-generated)\n"
        "  - full_name    (str, required)\n"
        "  - department   (str, optional)\n"
        "  - salary       (float, default 0.0)\n"
        "  - joining_date (datetime, defaults to now)\n"
    ),
}


# ═══════════════════════════════════════════════════════════════════════════════
# §4  Domain Keyword Routing Table
# ═══════════════════════════════════════════════════════════════════════════════
# Mapping heuristic — determines which ERP schemas are relevant to a given
# user input WITHOUT an additional LLM call.
#
#   Receipt / invoice / stock / product / item  → Inventory + Finance
#   Sale / order / customer / sold / purchase    → Sales + Finance
#   Payroll / employee / HR / hire / salary      → HR + Finance
#   Single-domain query (e.g. "show inventory")  → that domain only
#
# Each keyword maps to a SET of domain keys.  All matched sets are unioned.
# ═══════════════════════════════════════════════════════════════════════════════

DOMAIN_KEYWORDS: Dict[str, set[str]] = {
    # ─── Inventory triggers ───────────────────────────────────────────────
    "inventory":  {"inventory"},
    "stock":      {"inventory"},
    "product":    {"inventory"},
    "item":       {"inventory"},
    "sku":        {"inventory"},
    "restock":    {"inventory"},
    "warehouse":  {"inventory"},
    "reorder":    {"inventory"},
    # ─── Receipt / invoice triggers (cross-domain) ────────────────────────
    "receipt":    {"inventory", "finance"},
    "invoice":    {"inventory", "finance"},
    "purchase":   {"inventory", "finance"},
    "supplier":   {"inventory", "finance"},
    # ─── Sales triggers ───────────────────────────────────────────────────
    "sale":       {"sales"},
    "sales":      {"sales"},
    "sold":       {"sales"},
    "order":      {"sales"},
    "customer":   {"sales"},
    "revenue":    {"sales", "finance"},
    # ─── Finance triggers ─────────────────────────────────────────────────
    "finance":    {"finance"},
    "income":     {"finance"},
    "expense":    {"finance"},
    "ledger":     {"finance"},
    "account":    {"finance"},
    "payment":    {"finance"},
    "cost":       {"finance"},
    "profit":     {"finance"},
    "loss":       {"finance"},
    "budget":     {"finance"},
    # ─── HR triggers ──────────────────────────────────────────────────────
    "employee":   {"hr"},
    "employees":  {"hr"},
    "hr":         {"hr"},
    "payroll":    {"hr", "finance"},
    "salary":     {"hr", "finance"},
    "hire":       {"hr"},
    "department": {"hr"},
    "staff":      {"hr"},
    "joining":    {"hr"},
}


# ═══════════════════════════════════════════════════════════════════════════════
# §5  Dynamic Schema Router  (BUG-1a FIX: Priority-Weighted Routing)
# ═══════════════════════════════════════════════════════════════════════════════
# ROOT CAUSE of Bug 1:
#   The old keyword-union approach let Finance dominate because words like
#   "total", "amount", and "price" appear on every receipt.  The new router
#   uses ORDERED PRIORITY so Finance is always secondary when product/item
#   signals are present.
#
# Priority table:
#   Signal                                 → Modules (ordered)
#   ─────────────────────────────────────────────────────────────────────────
#   OCR JSON has line_items / product_name / sku / quantity → Inventory, Finance
#   text has "sold" / "customer"           → Sales, Finance
#   text has "invoice" / "receipt"         → Inventory, Finance
#   text has "salary" / "payroll"          → HR, Finance
#   text has "employee" / "staff"          → HR, Finance
#   text has ONLY money terms, no products → Finance (last-resort fallback)
# ═══════════════════════════════════════════════════════════════════════════════


def get_relevant_schemas(user_input: str | dict) -> str:
    """Analyse *user_input* (plain-text command OR OCR-parsed JSON dict) and
    return an ordered, priority-labelled schema description string for injection
    into the LLM system prompt.

    Finance is NEVER the sole active schema when product/item/OCR signals are
    present — it is always demoted to SECONDARY in that case.
    """
    import re

    # ── Step 1: Flatten input to a single searchable lowercase string ─────
    if isinstance(user_input, dict):
        # Serialise the whole OCR JSON so key names AND values are searchable.
        # e.g. presence of key "line_items" or "product_name" in the JSON text
        # is a high-confidence signal that this is a product receipt.
        flat_text = json.dumps(user_input, default=str).lower()
    else:
        flat_text = str(user_input).lower()

    # Word-level token set for fast membership tests
    tokens: set[str] = set(re.split(r"[^a-z0-9_]+", flat_text))

    # ── Step 2: Detect signal categories (ORDER MATTERS — highest wins) ───

    # PRODUCT / INVENTORY signals — explicit OCR JSON key names and common words
    # These override Finance because a receipt with products is NEVER finance-only.
    has_product_signal: bool = bool(tokens & {
        "line_items", "product_name", "item_name", "unit_cost", "unit_price",
        "product", "item", "sku", "quantity", "stock", "restock",
        "inventory", "warehouse", "reorder",
    })

    # SALES signals — indicate a customer-facing outward transaction
    has_sales_signal: bool = bool(tokens & {
        "sold", "customer", "client", "sale", "sales", "order", "revenue",
    })

    # INVOICE / RECEIPT cross-domain signals — touch both Inventory AND Finance
    has_invoice_signal: bool = bool(tokens & {
        "invoice", "receipt", "purchase", "supplier", "vendor",
    })

    # HR signals
    has_hr_signal: bool = bool(tokens & {
        "salary", "payroll", "employee", "employees", "staff", "hr",
        "hire", "department", "joining",
    })

    # Finance-only money signals (LAST RESORT — only if nothing else matched)
    has_finance_signal: bool = bool(tokens & {
        "amount", "total", "price", "cost", "payment", "expense", "income",
        "profit", "loss", "budget", "ledger", "finance",
    })

    # ── Step 3: Build ORDERED domain list ────────────────────────────────
    # The order determines which schema is labelled PRIMARY vs SECONDARY in
    # the LLM prompt.  The model is instructed to generate the PRIMARY module
    # record first.
    ordered_domains: List[str] = []

    def _add(domain: str) -> None:
        """Append domain only if not already in list."""
        if domain not in ordered_domains:
            ordered_domains.append(domain)

    # RULE 1 — Product / OCR structural signals → Inventory FIRST
    if has_product_signal or has_invoice_signal:
        _add("inventory")
        _add("finance")  # Finance is always secondary for product receipts

    # RULE 2 — Sales signals → Sales (insert after inventory if present)
    if has_sales_signal:
        # If inventory already claimed position 0, insert sales right after;
        # otherwise sales takes the lead.
        pos = 1 if "inventory" in ordered_domains else 0
        if "sales" not in ordered_domains:
            ordered_domains.insert(pos, "sales")
        _add("finance")

    # RULE 3 — HR signals → HR to the front (or after primary if sales/inventory)
    if has_hr_signal:
        if "hr" not in ordered_domains:
            ordered_domains.insert(0, "hr")
        _add("finance")

    # RULE 4 — Finance-only LAST RESORT (no product / HR / sales signal)
    if not ordered_domains:
        if has_finance_signal:
            ordered_domains = ["finance"]
            logger.info("Schema router: no product/HR/sales signals — Finance-only fallback")
        else:
            ordered_domains = list(SCHEMA_DESCRIPTIONS.keys())
            logger.info("Schema router: no signals detected — injecting ALL schemas")

    # ── CRITICAL SAFETY GUARD ──────────────────────────────────────────────
    # Finance must NEVER be the sole schema when product signals are present.
    # This prevents the Bug-1 misclassification even if the rules above miss
    # an edge case.
    if ordered_domains == ["finance"] and has_product_signal:
        ordered_domains = ["inventory", "finance"]
        logger.warning(
            "Schema router safety guard triggered: Finance-only overridden "
            "because OCR product signals detected in input."
        )

    # ── Step 4: Assemble labelled schema string ───────────────────────────
    # Each domain is labelled PRIMARY or SECONDARY so the LLM system prompt
    # can instruct the model to output the primary module record first.
    schema_parts: List[str] = []
    for i, domain in enumerate(ordered_domains):
        desc = SCHEMA_DESCRIPTIONS.get(domain, "")
        if desc:
            priority_label = "PRIMARY" if i == 0 else "SECONDARY"
            schema_parts.append(f"[{domain.upper()} — {priority_label}]\n{desc}")

    logger.info("Schema router matched domains (ordered): %s", ordered_domains)
    return "\n---\n".join(schema_parts)


# ═══════════════════════════════════════════════════════════════════════════════
# §6  LLM Client Configuration
# ═══════════════════════════════════════════════════════════════════════════════
# Hard-constraint:  MUST use the `openai` package, NOT `transformers`.
# Endpoint:          HuggingFace Serverless Inference Router.
# Model:             Qwen/Qwen2.5-7B-Instruct
# ═══════════════════════════════════════════════════════════════════════════════

_HF_API_KEY: str = os.environ.get("HF_API_KEY", "")

_llm_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=_HF_API_KEY,
)

_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


# ═══════════════════════════════════════════════════════════════════════════════
# §6b  Single-Action Validator (shared by §7)
# ═══════════════════════════════════════════════════════════════════════════════


def _validate_single_action(action_dict: Any, index: int = 0) -> Dict[str, Any] | None:
    """Validate one LLM-generated action dict.

    Returns the dict unchanged on success, or ``None`` on any validation
    failure (with the error reason logged).

    Parameters
    ----------
    action_dict : Any
        Should be a dict with keys ``action``, ``target_table``, ``data``.
    index : int
        Position in the enclosing array (for error messages).
    """
    if not isinstance(action_dict, dict):
        logger.error("Action[%d] is not a dict — got %s", index, type(action_dict))
        return None

    required_keys = {"action", "target_table", "data"}
    if not required_keys.issubset(action_dict.keys()):
        missing = required_keys - action_dict.keys()
        logger.error(
            "Action[%d] missing required keys: %s — full payload: %s",
            index, missing, action_dict,
        )
        return None

    if action_dict["action"] not in {"INSERT", "UPDATE", "DELETE"}:
        logger.error(
            "Action[%d] invalid verb '%s' — expected INSERT | UPDATE | DELETE",
            index, action_dict["action"],
        )
        return None

    if not isinstance(action_dict["data"], dict):
        logger.error(
            "Action[%d] 'data' field is not a dict — got %s",
            index, type(action_dict["data"]),
        )
        return None

    return action_dict


# ═══════════════════════════════════════════════════════════════════════════════
# §7  The Agent Function  (BUG-1b / BUG-1c FIX: Multi-module prompt + list output)
# ═══════════════════════════════════════════════════════════════════════════════


def generate_database_action(
    user_input: str | dict,
    ocr_json: dict | None = None,
) -> List[Dict[str, Any]] | Dict[str, Any] | None:
    """Call the LLM to produce a typed JSON action payload for a database
    mutation.

    Parameters
    ----------
    user_input : str | dict
        Either a plain-text user command (e.g. ``"Add 5 laptops to inventory"``)
        or a pre-parsed OCR JSON dict.
    ocr_json : dict | None
        Optional secondary OCR-parsed JSON.  When provided, its content is
        merged into the user message for richer context.

    Returns
    -------
    list[dict] | dict | None
        On success:
          - A ``list[dict]`` when the receipt spans multiple ERP modules
            (e.g. Inventory + Finance for a purchase receipt).
          - A single ``dict`` when only one module is affected.
        Each dict has exactly three keys::

            {
                "action":       "INSERT" | "UPDATE" | "DELETE",
                "target_table": "<table_name>",
                "data":         { "<field>": <value>, ... }
            }

        For receipts with multiple products, the inventory action's ``data``
        field will contain a ``line_items`` array::

            {
                "action": "INSERT",
                "target_table": "inventory_items",
                "data": {
                    "line_items": [
                        {"item_name": "A", "sku": "A-001", "quantity": 5, "unit_cost": 10.0},
                        ...
                    ]
                }
            }

        Returns ``None`` on any failure (bad JSON, timeout, missing keys).

    Error Handling
    --------------
    - ``json.JSONDecodeError``   → raw output logged, returns None.
    - ``openai.APITimeoutError`` → error logged, returns None.
    - Missing required keys      → logged, returns None.
    """

    # ── 1. Select relevant schemas (priority-weighted, Bug-1a fixed) ──────
    schemas = get_relevant_schemas(user_input)

    # ── 2. Build system prompt (Bug-1b fix: multi-module receipt awareness) ─
    # KEY CHANGE from v1.0:
    #   OLD: "Respond with ONE JSON object only — no arrays."
    #   NEW: Explicitly instructs the model that purchase receipts are
    #        inventory-restocking events AND financial expense events.
    #        Model must output a JSON ARRAY when multiple modules are needed.
    system_prompt = (
        "You are a multi-module ERP database agent for SmartBiz AI.\n"
        "Your job is to map incoming receipt or command data to the correct "
        "ERP database table(s).\n\n"

        # ── THE CRITICAL RULE THAT FIXES BUG 1 ────────────────────────────
        "CRITICAL RULE — PURCHASE RECEIPTS:\n"
        "A purchase receipt is NOT purely a finance event. "
        "It is an INVENTORY RESTOCKING event that also generates a FINANCIAL "
        "expense record.\n"
        "When you see product line items (item names, quantities, unit prices), "
        "you MUST produce records for BOTH inventory_items AND finance_entries.\n\n"

        "OUTPUT FORMAT:\n"
        "If the receipt spans MULTIPLE modules, respond with a JSON ARRAY:\n"
        "[\n"
        "  {\"action\": \"INSERT\", \"target_table\": \"<primary_table>\", "
        "\"data\": { ... }},\n"
        "  {\"action\": \"INSERT\", \"target_table\": \"<secondary_table>\", "
        "\"data\": { ... }}\n"
        "]\n"
        "If the input affects only ONE module, respond with a SINGLE JSON object:\n"
        "{\"action\": \"INSERT\" | \"UPDATE\" | \"DELETE\", "
        "\"target_table\": \"<table>\", \"data\": { ... }}\n\n"

        "MULTI-MODULE RULES:\n"
        "1. PURCHASE RECEIPT with line items:\n"
        "   - One inventory_items action with ALL products in a 'line_items' array:\n"
        "     {\"action\": \"INSERT\", \"target_table\": \"inventory_items\",\n"
        "      \"data\": {\"line_items\": [{\"item_name\": \"X\", \"sku\": \"X-001\", "
        "\"quantity\": 10, \"unit_cost\": 5.0}, ...]}}\n"
        "   - One finance_entries action for the grand total:\n"
        "     {\"action\": \"INSERT\", \"target_table\": \"finance_entries\",\n"
        "      \"data\": {\"entry_type\": \"EXPENSE\", \"amount\": <grand_total>, "
        "\"description\": \"Purchase receipt\", \"entry_date\": \"YYYY-MM-DDTHH:MM:SS\"}}\n"
        "2. SALES RECEIPT: sale_records + finance_entries (entry_type='REVENUE').\n"
        "3. PAYROLL: hr_employees + finance_entries (entry_type='EXPENSE').\n\n"

        "FIELD RULES:\n"
        "- Do NOT include primary key fields (auto-generated by the database).\n"
        "- entry_type: must be exactly 'REVENUE' or 'EXPENSE'.\n"
        "- If sku is missing from the receipt, generate one from the item name: "
        "take the first 8 alphanumeric characters, uppercase, append a dash and "
        "a 3-digit index (e.g. \"COFFEELAT-001\").\n"
        "- DATE FIELDS (entry_date, sale_date, joining_date): "
        "  * If a date IS explicitly printed on the receipt, output it in ISO-8601 format: YYYY-MM-DDTHH:MM:SS.\n"
        "  * If a date is NOT visible on the receipt, OMIT the date key entirely. "
        "    Do NOT generate placeholder strings such as {{current_datetime}}, "
        "    {{date}}, <date>, [date], or any other template/variable syntax. "
        "    Omitting the field is always safer than guessing.\n\n"

        "Respond ONLY with valid JSON (array or object). "
        "No explanation. No markdown fences. No preamble.\n\n"
        "Available database schemas (in priority order for this input):\n"
        f"{schemas}\n"
    )

    # ── 3. Build user message ─────────────────────────────────────────────
    # Combine user_input and ocr_json into a single coherent string.
    if isinstance(user_input, dict):
        user_message = f"OCR/Parsed Input:\n{json.dumps(user_input, indent=2, default=str)}"
    else:
        user_message = f"User request: {user_input}"

    if ocr_json is not None:
        user_message += f"\n\nAdditional OCR data:\n{json.dumps(ocr_json, indent=2, default=str)}"

    # ── 4. Call the LLM ──────────────────────────────────────────────────
    try:
        response = _llm_client.chat.completions.create(
            model=_MODEL_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,   # Near-deterministic for structured output
            max_tokens=2000,   # Increased: multi-action array needs more tokens
        )

        raw: str = response.choices[0].message.content or ""

    except openai.APITimeoutError as e:
        # Hard-constraint: catch APITimeoutError explicitly
        logger.error("LLM API timeout: %s", e)
        return None

    except Exception as e:
        # Catch-all for network errors, auth errors, etc.
        logger.error("LLM API call failed: %s", e)
        return None

    # ── 5. Sanitise raw output ────────────────────────────────────────────
    # The LLM may wrap output in ```json ... ``` fences.  Strip them.
    sanitised = raw.strip().removeprefix("```json").removesuffix("```").strip()

    # ── 5b. Repair common LLM JSON mistakes ──────────────────────────────
    # The model sometimes closes objects with )) instead of }} or mixes
    # closing brackets. Replace )) that appear where }} is expected.
    import re as _re
    sanitised = _re.sub(r"\)\)", "}}", sanitised)
    # Also fix single ) closing an object
    sanitised = _re.sub(r"(?<=\s)\)(?=[,\]\s])", "}", sanitised)

    # ── 6. Parse JSON (Bug-1c fix: accept both array and single-object) ──
    try:
        parsed = json.loads(sanitised)
    except json.JSONDecodeError as e:
        # Hard-constraint: catch JSONDecodeError, log raw, return None
        logger.error(
            "Failed to parse LLM output as JSON.\n"
            "  JSONDecodeError: %s\n"
            "  Raw output: %s",
            e,
            raw,
        )
        return None

    # ── 7. Validate: handle BOTH list[dict] (multi-module) and dict (single)
    if isinstance(parsed, list):
        # ── Multi-action array ────────────────────────────────────────────
        if len(parsed) == 0:
            logger.error("LLM returned an empty action array — nothing to do.")
            return None

        validated: List[Dict[str, Any]] = []
        for idx, action_item in enumerate(parsed):
            result = _validate_single_action(action_item, index=idx)
            if result is None:
                return None  # Reject the entire batch if any action is invalid
            validated.append(result)

        logger.info(
            "LLM generated %d actions: %s",
            len(validated),
            [(a["action"], a["target_table"]) for a in validated],
        )
        return validated  # Returns list[dict]

    elif isinstance(parsed, dict):
        # ── Single-action object ──────────────────────────────────────────
        result = _validate_single_action(parsed)
        if result is None:
            return None

        logger.info(
            "LLM generated 1 action — action=%s  table=%s  fields=%d",
            result["action"],
            result["target_table"],
            len(result["data"]),
        )
        return result  # Returns dict

    else:
        logger.error(
            "LLM output is neither a JSON object nor a JSON array — got %s.\n"
            "Raw output: %s",
            type(parsed),
            raw,
        )
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# §8  Module-level Convenience
# ═══════════════════════════════════════════════════════════════════════════════
# When this module is run directly, create all tables and print confirmation.
# Useful during initial setup / migration.
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Initialising SmartBiz AI database schemas...")
    init_db()
    print("✓ All tables created / verified.")

    # Quick smoke test: try schema routing
    test_input = "Add 5 laptops to inventory at $999 each"
    print(f"\nSchema router test for: '{test_input}'")
    print(get_relevant_schemas(test_input))
