# SmartBiz AI — Backend Analysis & Diagram Reference

> Purpose: a single source of truth for drawing **Use-Case**, **Class**, **Sequence**, and **ERD**
> diagrams. Every entity, attribute (exact name + type), function, endpoint, actor, and relationship
> below is taken directly from the code in `receipt_ocr/`.

---

## 1. System Overview

**SmartBiz AI** is an AI-driven ERP backend (FastAPI + SQLModel/PostgreSQL) with a natural-language
chat interface. A user types a business command ("sell 2 belt at 40"); an LLM router classifies the
**intent**, the system builds a **Human-in-the-Loop (HITL)** preview, and only after the user
confirms is the database mutated. It covers six ERP domains: **Inventory, Sales, Finance, HR,
Production (manufacturing), and Supply Chain (SCM)** — plus Auth, Audit, CRM, and AI chat.

### 1.1 Architecture layers (for a component/class diagram)

| Layer | Files | Responsibility |
|-------|-------|----------------|
| **API / Controller** | `main.py` | ~70 REST endpoints, RBAC dependencies, request/response models, lifespan + scheduler |
| **Orchestration** | `app.py` | OCR pipeline, chat dispatch, HITL preview build, execution routing |
| **AI / NLU** | `chat_engine.py`, `database_agent.py`, `robust_inference.py`, `memory_service.py`, `embedding_service.py` | Intent routing, LLM calls (Groq), heuristics, prompt building, semantic memory |
| **Domain Services** | `database_execution.py`, `cost_service.py`, `production_service.py`, `scm_service.py`, `finance_service.py`, `payroll_service.py`, `executive_service.py`, `admin_service.py`, `invoice_service.py`, `report_service.py`, `report_pdf_service.py`, `email_service.py` | Business logic per domain |
| **Cross-cutting** | `auth_middleware.py`, `audit_service.py`, `hitl_ui.py`, `db_utils.py`, `live_cache.py`, `unit_constants.py`, `tz_utils.py` | Auth/RBAC, audit trail, validation, read helpers, caching, units, timezone |
| **Persistence** | `database_agent.py` (SQLModel classes + engine) | 19 tables, PostgreSQL |

### 1.2 Core request pipeline (the heart of the system)

```
User → POST /api/chat → app.handle_chat → chat_engine.process_chat (intent routing)
     → returns {intent: read_db | modify_db | chat, payload, response}
     → if modify_db: frontend shows HITL card → user confirms
     → POST /api/execute-action → hitl_ui.validate_action_payload
     → database_execution.execute_single_action (mutates DB + audit_service.write_audit)
```

---

## 2. Actors & RBAC (Use-Case Diagram)

Authentication is JWT (`auth_middleware.py`). The JWT payload carries `{sub: user_id, role, name, exp}`.
There are **4 roles** with a strict privilege hierarchy, enforced by dependency factories.

### 2.1 Actors (roles)

| Actor (role) | Description |
|--------------|-------------|
| **Admin** | Full access — approvals, role changes, config, deletes, all reads/writes |
| **Manager** | Operations — production, SCM, HR read, inventory, sales |
| **Accountant** | Finance/reports read + finance data |
| **Cashier** | Sales + customers + chat (least privilege default) |
| *(System / Scheduler)* | Non-human actor: APScheduler jobs (daily executive summary, auto-reorder) |

### 2.2 Role → dependency mapping (`auth_middleware.py`)

| Dependency | Allowed roles |
|-----------|---------------|
| `require_admin` | Admin |
| `require_manager` | Admin, Manager |
| `require_finance` | Admin, Manager, Accountant |
| `require_hr_read` | Admin, Manager |
| `require_sales` | Admin, Manager, Cashier |
| `require_any_staff` | Admin, Manager, Cashier, Accountant |

Functions: `create_access_token(data)`, `get_current_user(token)`, `require_role(*roles)`,
`user_has_role(current_user, *roles)`. Config: `SECRET_KEY`, `ALGORITHM="HS256"`,
`ACCESS_TOKEN_EXPIRE_MINUTES = 480` (8h).

---

## 3. Data Model / ERD

**19 tables.** Legend: 🔑 = primary key, 🔗 = foreign key (hard, DB-enforced), 〜 = soft reference
(indexed column, validated in code — NO DB FK). All timestamps default to `local_now()` (Asia/Karachi).

### 3.1 `inventory_items` — `InventoryItem`
Finished-goods stock. Multiple batch rows can share a `sku` (non-unique).

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 item_id | Optional[int] | PK, auto |
| item_name | str | indexed |
| sku | str | indexed (NOT unique) |
| quantity | int | default 0; CHECK ≥ 0 |
| unit_cost | float | default 0.0; CHECK ≥ 0 |
| reorder_level | int | default 10; CHECK ≥ 0 |
| unit_of_measure | str | default "pcs" |
| batch_number | Optional[str] | indexed |
| expiry_date | Optional[date] | FIFO / expiry alerts |
| selling_price | Optional[float] | set at batch FINISHED |
| cost_of_goods_sold | Optional[float] | COGS, set at batch FINISHED |
| profit_margin_pct | Optional[float] | set at batch FINISHED |
| created_at | Optional[datetime] | FIFO fallback sort key |

### 3.2 `raw_materials` — `RawMaterial`
Consumed by Production (BOM). Structurally parallel to InventoryItem.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 item_id | Optional[int] | PK |
| item_name | str | indexed |
| sku | str | indexed (NOT unique) |
| quantity | int | default 0 |
| unit_cost | float | default 0.0 |
| reorder_level | int | default 10 |
| unit_of_measure | str | default "pcs" |
| batch_number | Optional[str] | indexed |
| expiry_date | Optional[date] | |
| supplier | Optional[str] | raw-material-only |
| lead_time_days | Optional[int] | raw-material-only |
| material_grade | Optional[str] | raw-material-only |
| created_at | Optional[datetime] | |

### 3.3 `sale_records` — `SaleRecord`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 sale_id | Optional[int] | PK |
| 🔗 item_id | Optional[int] | → inventory_items.item_id |
| item_name | Optional[str] | |
| customer_name | Optional[str] | |
| 🔗 customer_id | Optional[int] | → customers.id |
| quantity_sold | int | default 1; CHECK > 0 |
| unit_of_measure | str | default "pcs" |
| unit_price | Optional[float] | selling price/unit; CHECK ≥ 0 |
| sale_price | float | legacy = grand_total |
| sale_date | datetime | |
| subtotal | Optional[float] | |
| discount_applied | Optional[float] | CHECK ≥ 0 |
| tax_rate | Optional[float] | CHECK 0–100 |
| tax_amount | Optional[float] | |
| grand_total | Optional[float] | |
| pdf_filename | Optional[str] | invoice PDF |
| cost_price | Optional[float] | COGS snapshot at sale time |
| profit_amount | Optional[float] | grand_total − cost_price×qty |

### 3.4 `finance_entries` — `FinanceEntry`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 entry_id | Optional[int] | PK |
| entry_type | str | CHECK IN ('REVENUE','EXPENSE') |
| amount | float | default 0.0; CHECK ≥ 0 |
| expense_category | Optional[str] | indexed |
| description | Optional[str] | |
| entry_date | datetime | |
| created_at | datetime | indexed |

### 3.5 `hr_employees` — `HREmployee`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 employee_id | Optional[int] | PK |
| full_name | str | |
| department | Optional[str] | |
| salary | float | default 0.0; CHECK ≥ 0 |
| base_salary | Optional[float] | CHECK null or ≥ 0 |
| email | Optional[str] | |
| phone | Optional[str] | |
| address | Optional[str] | |
| employee_code | Optional[str] | |
| is_active | bool | default True, indexed |
| joining_date | datetime | |

### 3.6 `attendance_logs` — `AttendanceLog`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| 🔗 employee_id | int | → hr_employees.employee_id, indexed |
| date | date | indexed |
| status | str | CHECK IN ('Present','Absent','Late','Leave') |
| created_at | datetime | |

### 3.7 `leave_requests` — `LeaveRequest`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| 🔗 employee_id | int | → hr_employees.employee_id, indexed |
| start_date | date | |
| end_date | date | CHECK end ≥ start |
| reason | Optional[str] | |
| is_paid_leave | bool | default False |
| status | str | CHECK IN ('Pending','Approved','Rejected') |
| created_at | datetime | |

### 3.8 `users` — `User`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| name | str | |
| contact_number | Optional[str] | |
| email | str | unique, indexed |
| hashed_password | str | bcrypt |
| department | str | default "Pending" |
| role | str | default "Cashier"; CHECK IN ('Admin','Manager','Cashier','Accountant'); indexed |
| is_approved | bool | default False (admin approval gate) |
| created_at | datetime | |

### 3.9 `customers` — `Customer`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| full_name | str | indexed |
| email | Optional[str] | |
| phone | Optional[str] | |
| address | Optional[str] | |
| company_name | Optional[str] | |
| notes | Optional[str] | |
| created_at | datetime | |

### 3.10 `chat_messages` — `ChatMessage`
Persistent chat with 48h TTL.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| session_id | str | default "default_user", indexed |
| role | str | CHECK IN ('user','assistant') |
| content | str | |
| created_at | datetime | |

### 3.11 `audit_log` — `AuditLog`
Immutable, append-only. Never updated/deleted.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| 〜 user_id | Optional[int] | soft ref → users.id |
| user_name | Optional[str] | denormalized |
| action | str | see AuditAction constants |
| module | str | default "system" (inventory/sales/finance/hr/production/scm) |
| target_table | Optional[str] | |
| target_id | Optional[int] | |
| description | Optional[str] | |
| before_state | Optional[dict] | JSONB snapshot |
| after_state | Optional[dict] | JSONB snapshot |
| ip_address | Optional[str] | |
| created_at | datetime | |

### 3.12 `bom_items` — `BOMItem`
Bill of Materials: one raw material needed per finished unit.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 bom_id | Optional[int] | PK |
| 〜 finished_product_sku | str | soft ref → inventory_items.sku, indexed |
| 〜 raw_material_sku | str | soft ref → raw_materials.sku, indexed |
| quantity_per_unit | float | CHECK > 0 |
| unit_of_measure | str | default "pcs" |
| created_at | Optional[datetime] | |
| | | UNIQUE(finished_product_sku, raw_material_sku) |

### 3.13 `universal_cost_config` — `UniversalCostConfig`
Single global default row (config_id=1).

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 config_id | Optional[int] | PK (always 1) |
| direct_labor_per_unit | float | default 0.0 |
| moh_per_unit | float | default 0.0 (Mfg Overhead) |
| sga_per_unit | float | default 0.0 (SG&A) |
| logistics_per_unit | float | default 0.0 |
| target_margin_pct | float | default 30.0 |
| updated_at | Optional[datetime] | |
| updated_by_name | Optional[str] | |

### 3.14 `product_cost_configs` — `ProductCostConfig`
Per-product OR per-batch cost override (product_sku NOT unique).

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 config_id | Optional[int] | PK |
| product_sku | str | indexed |
| product_name | str | |
| 〜 batch_id | Optional[int] | indexed; null = product-level, set = batch override |
| direct_labor_per_unit | float | default 0.0 |
| moh_per_unit | float | default 0.0 |
| sga_per_unit | float | default 0.0 |
| logistics_per_unit | float | default 0.0 |
| target_margin_pct | float | default 30.0 |
| fixed_selling_price | Optional[float] | overrides formula when set |
| created_at | Optional[datetime] | |
| updated_at | Optional[datetime] | |

### 3.15 `batch_cost_breakdowns` — `BatchCostBreakdown`
Immutable cost record written at batch FINISHED.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 breakdown_id | Optional[int] | PK |
| 🔗 batch_id | int | → production_batches.batch_id, indexed |
| product_sku | str | indexed |
| product_name | str | |
| quantity_produced | int | |
| direct_material_cost_per_unit | float | from BOM |
| direct_labor_per_unit | float | |
| moh_per_unit | float | |
| sga_per_unit | float | |
| logistics_per_unit | float | |
| total_cost_per_unit | float | |
| total_batch_cost | float | |
| selling_price_set | float | |
| target_margin_pct | float | |
| config_source | str | default "universal" (universal/product/batch) |
| created_at | Optional[datetime] | |

### 3.16 `production_batches` — `ProductionBatch`
Lifecycle: PENDING → ASSEMBLING → QC → FINISHED.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 batch_id | Optional[int] | PK |
| product_sku | str | indexed |
| product_name | str | denormalized |
| quantity_to_produce | int | |
| unit_of_measure | str | default "pcs" |
| 🔗 assigned_to | Optional[int] | → hr_employees.employee_id |
| assigned_to_name | Optional[str] | denormalized |
| deadline | Optional[date] | |
| status | str | default "PENDING"; CHECK IN (PENDING/ASSEMBLING/QC/FINISHED); indexed |
| notes | Optional[str] | |
| 🔗 created_by | Optional[int] | → users.id |
| created_by_name | Optional[str] | |
| created_at | Optional[datetime] | |
| finished_at | Optional[datetime] | set at FINISHED |

### 3.17 `vendors` — `Vendor`

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 vendor_id | Optional[int] | PK |
| name | str | indexed |
| contact_person | Optional[str] | |
| contact_email | Optional[str] | |
| contact_phone | Optional[str] | |
| lead_time_days | int | default 7 |
| address | Optional[str] | |
| category | Optional[str] | |
| notes | Optional[str] | |
| is_active | bool | default True, indexed |
| is_default | bool | default False (auto-reorder default) |
| email_enabled | bool | default False (Brevo email alerts) |
| whatsapp_number | Optional[str] | legacy, unused |
| whatsapp_enabled | bool | legacy, unused |
| created_at | Optional[datetime] | |

### 3.18 `purchase_orders` — `PurchaseOrder`
Lifecycle: DRAFT → SENT → RECEIVED (or CANCELLED).

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 po_id | Optional[int] | PK |
| 🔗 vendor_id | Optional[int] | → vendors.vendor_id, indexed |
| vendor_name | Optional[str] | denormalized |
| item_name | str | indexed |
| sku | Optional[str] | |
| target_table | str | default "inventory_items" (or raw_materials) |
| quantity | int | default 0 |
| unit_cost | float | default 0.0 |
| total_cost | float | default 0.0 |
| unit_of_measure | str | default "pcs" |
| status | str | default "DRAFT"; CHECK IN (DRAFT/SENT/RECEIVED/CANCELLED); indexed |
| is_auto_generated | bool | default False, indexed (auto-reorder) |
| expected_date | Optional[date] | |
| notes | Optional[str] | |
| received_quantity | Optional[int] | |
| 🔗 created_by | Optional[int] | → users.id |
| created_by_name | Optional[str] | |
| created_at | Optional[datetime] | |
| received_at | Optional[datetime] | |
| email_sent | bool | default False (Brevo) |
| email_sent_at | Optional[datetime] | |
| email_error | Optional[str] | |
| wa_message_sent / wa_message_id / wa_sent_at / wa_error | legacy | unused |

### 3.19 `ai_feedback` — `AIFeedback`
Append-only log of thumbs-down on AI responses.

| Attribute | Type | Notes |
|-----------|------|-------|
| 🔑 id | Optional[int] | PK |
| 〜 message_id | Optional[int] | soft ref → chat_messages.id |
| session_id | Optional[str] | indexed |
| user_id | Optional[int] | indexed |
| user_name | Optional[str] | |
| user_query | str | |
| ai_response | Optional[str] | |
| intent_detected | Optional[str] | read_db/modify_db/chat |
| target_table | Optional[str] | |
| feedback_type | str | default "wrong_answer" |
| user_comment | Optional[str] | |
| created_at | datetime | |

### 3.20 Relationship summary (for ERD lines)

| From (child) | FK column | To (parent) | Type | Cardinality |
|--------------|-----------|-------------|------|-------------|
| sale_records | item_id | inventory_items | 🔗 hard | many-1 |
| sale_records | customer_id | customers | 🔗 hard | many-1 |
| attendance_logs | employee_id | hr_employees | 🔗 hard | many-1 |
| leave_requests | employee_id | hr_employees | 🔗 hard | many-1 |
| production_batches | assigned_to | hr_employees | 🔗 hard | many-1 |
| production_batches | created_by | users | 🔗 hard | many-1 |
| batch_cost_breakdowns | batch_id | production_batches | 🔗 hard | 1-1 (per finish) |
| purchase_orders | vendor_id | vendors | 🔗 hard | many-1 |
| purchase_orders | created_by | users | 🔗 hard | many-1 |
| bom_items | finished_product_sku | inventory_items.sku | 〜 soft | many-1 |
| bom_items | raw_material_sku | raw_materials.sku | 〜 soft | many-1 |
| product_cost_configs | batch_id | production_batches | 〜 soft | many-1 |
| product_cost_configs | product_sku | inventory_items.sku | 〜 soft | many-1 |
| audit_log | user_id | users | 〜 soft | many-1 |
| ai_feedback | message_id | chat_messages | 〜 soft | many-1 |

---

## 4. Module / Class Catalog (Class Diagram)

Each Python module is a cohesive component. Treat each as a "class" whose public functions are its
methods. Signatures are exact.

### 4.1 `database_agent.py` — ORM + LLM action router
- Holds all 19 SQLModel classes (§3) + `AuditAction` (constants) + `engine`.
- `get_password_hash(password)`, `verify_password(plain, hashed)`
- `save_chat_message(session_id, role, content, db_session) → ChatMessage`
- `get_recent_chat_history(session_id, db_session) → list` (last 48h)
- `cleanup_old_chats(db_session)` (delete > 48h)
- `init_db()` — create_all + `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations + seed universal cost config
- `get_session() → Session` (context-manager session factory)
- `get_relevant_schemas(user_input) → str` (dynamic schema router for the LLM)
- `generate_database_action(...)` — calls the LLM, sanitizes, returns typed action payload
- `_validate_single_action(action_dict, index)`

### 4.2 `chat_engine.py` — Intent routing / NLU brain
- `process_chat(...)` — **main entry**: classify intent → route to read/modify/chat
- `_CircuitBreaker` (class) — LLM failure protection
- Heuristic routers (regex/keyword, run before the LLM to save tokens):
  `_heuristic_read_route`, `_heuristic_modify_route`, `_heuristic_production_route`,
  `_heuristic_schema_protection`, `_heuristic_fallback_chain`, `_handle_casual_message`
- `_detect_table`, `_guess_table_from_keywords`, `_extract_json`
- Prompt building: `_build_grounding_block`, `_build_memory_block`, `_build_system_prompt`,
  `profile_prompt_length`
- `generate_executive_summary(kpi_dict) → str`

### 4.3 `app.py` — Orchestration + OCR
- `get_extractor()`, `run_ocr(image_bytes)`, `run_agent(ocr_result, user_command)`
- `handle_chat(user_input, history, db_session, session_id) → dict` — chat orchestration
- `_dispatch_chat(...)` — builds HITL previews (incl. **sale preview with profit**), routes intents
- `execute_action(payload) → dict` — routes confirmed actions to the executor
- Helpers: `_normalise_ocr_payload`, `_chat`, `_rm_clarify_question`, `_rm_build_add_preview`,
  `_handle_raw_material_clarification`, `_build_cached_grounding`, `_build_production_pending`,
  `_read_result_is_empty`, `_generate_teach_hint`, `_empty_read_response`, `_drop_stale_clarification`

### 4.4 `database_execution.py` — Write executor (the only place that mutates domain tables)
- `execute_single_action(action_dict) → dict` — **main dispatcher** for INSERT/UPDATE/DELETE per table
- `execute_sale_cascade(data, session) → dict` — FIFO deduct + sale row + REVENUE finance entry + audit
- `execute_inventory_upsert(data, session, target_table) → dict`
- `execute_batch_inventory(payload, target_table) → dict`
- `execute_orm_action(actions) → dict`
- `execute_advanced_query(payload, db_session) → dict` — SELECT/AGGREGATE/GROUP_BY reads
- `preview_sale(item_name, quantity_sold, unit_price=0, discount_pct=0, tax_rate=0) → dict` — cost/sell/profit preview
- `preview_inventory_upsert(item_name, target_table) → dict`
- `lookup_unit_costs(line_items) → list`, `generate_new_sku(item_name, target_table)`,
  `enrich_inventory_payload(payload, target_table)`
- FIFO internals: `_fuzzy_find_inventory_batches`, `_deduct_inventory_fifo`, `_strip_plural`,
  `_cast_fields`, `_sanitize_data`, `_inv_model`, `_refresh_grounding_cache`

### 4.5 `db_utils.py` — Read + grounding helpers
- `execute_read_db(engine, target_table, search_term) → dict` — plain keyword reads
- `build_where_clause(table, search_term) → (sql, params)`
- `get_table_columns(engine, table_name) → list`
- `get_chat_grounding_context(db_session) → dict`, `get_table_grounding_sample(table_name) → list`
- Alerts: `get_low_stock_alerts`, `get_expiry_alerts`, `get_raw_material_alerts`
- Constants: `ALLOWED_TABLES` (read-whitelist), `JOIN_MAP`, `_GROUNDING_COLUMNS`

### 4.6 `hitl_ui.py` — Pre-execution validation
- `validate_action_payload(payload) → dict` — **gate** run before execution
- `_clean_data`, `_validate_business_rules`, `_is_hallucinated`

### 4.7 `cost_service.py` — Product costing engine
- `get_effective_cost_config(product_sku, product_name, batch_id, session) → dict` — priority: batch → product → universal
- `compute_direct_material_cost(product_sku, session) → float` (from BOM)
- `compute_and_apply_batch_cost(batch, session) → dict` — at FINISHED: compute cost, set inventory selling_price/COGS, write BatchCostBreakdown
- `get_or_create_cost_config(product_sku, product_name, session)`, `upsert_cost_config(data, session)`
- `save_batch_cost_override(batch_id, product_sku, product_name, override, session)`, `_merge_config(...)`

### 4.8 `production_service.py` — Manufacturing
- `create_batch(product_sku, quantity_to_produce, assigned_to_id, deadline, notes, created_by_id, cost_override=None) → dict`
- `update_batch_status(batch_id, new_status) → dict` — **FINISHED** triggers FIFO raw deduction + finished-goods add + `cost_service.compute_and_apply_batch_cost` + audit (atomic)
- `get_all_batches(status_filter)`, `get_batch_by_id(batch_id)`, `get_production_kpis()`
- BOM: `get_bom_items(sku)`, `get_all_bom_items()`, `create_bom_item(...)`, `delete_bom_item(bom_id)`
- `_serialize_batch`, `_bom_to_dict`

### 4.9 `scm_service.py` — Supply chain
- Vendors: `get_all_vendors(active_only)`, `get_vendor_by_id(id)`, `create_vendor(...)`,
  `update_vendor(vendor_id, data)`, `delete_vendor(vendor_id)` (soft)
- POs: `get_all_purchase_orders(status_filter)`, `get_purchase_order_by_id(po_id)`,
  `create_purchase_order(...)`, `update_po_status(po_id, new_status)` — **SENT** emails vendor (Brevo) + persists email_*; **RECEIVED** restocks + books Procurement EXPENSE + audit
- Automation: `run_auto_reorder()` (scheduler; scans low stock → DRAFT POs), `get_reorder_forecast()`, `get_scm_kpis()`, `_scan_low_stock(session)`
- Serializers: `_vendor_to_dict`, `_po_to_dict`

### 4.10 `finance_service.py`
- `generate_profit_and_loss(month, year, db_session) → dict`
- `get_top_products(db_session, limit=10) → list`

### 4.11 `payroll_service.py`
- `execute_monthly_payroll(month, year, db_session) → dict` — computes net pay (base − attendance/leave deductions), books EXPENSE, audits

### 4.12 `executive_service.py` — KPI engine
- `get_all_kpis(range_key="week") → dict` (aggregates all KPIs)
- Individual KPIs: `get_units_produced`, `get_labor_efficiency`, `get_cogs_and_margin`,
  `get_top_revenue_sku`, `get_po_fulfillment_rate`, `get_payroll_revenue_ratio`,
  `get_stockout_risk_count`, `get_labor_efficiency_trend`
- Summary cache: `get_cached_summary(db_session)`, `cache_summary(summary, kpi_dict, db_session)`
- `_resolve_date_range(range_key) → (start, end)`

### 4.13 `admin_service.py`
- `get_approved_leaves(db_session)`, `update_user_profile(...)`, `change_user_password(...)`

### 4.14 `audit_service.py` — Audit trail writer (cross-cutting)
- `write_audit(action, module, target_table, target_id, description, before_state, after_state, session=None)` — writes one AuditLog row
- `set_request_context(user_id, user_name, ip)`, `clear_request_context()`, `_model_to_dict(obj)`

### 4.15 `memory_service.py` — Semantic memory (pgvector)
- `store_memory(...)`, `retrieve_relevant_memories(...)`, `should_store_as_memory(user_input, chat_response) → (bool, type, text)`, `_connect()`

### 4.16 `embedding_service.py` — `get_embedding_model()`, `embed_text(text)`, `embed_batch(texts)`

### 4.17 `invoice_service.py` — `generate_invoice_pdf(...)` (sale → PDF)

### 4.18 `report_service.py` / `report_pdf_service.py`
- `generate_table_pdf(title, content)`, `generate_report_pdf(...)`, `_safe(text)`

### 4.19 `email_service.py` — Brevo transactional email
- `is_configured() → bool`, `send_po_email(...)`, `send_test_email(to_email, to_name)`

### 4.20 `live_cache.py` — grounding cache: `get_cached_grounding()`, `refresh_cache_table(...)`, `refresh_all()`

### 4.21 `unit_constants.py` — `VALID_UNITS`, `DEFAULT_UNIT="pcs"`, `UNIT_LABELS`, `UNIT_GROUPS`, `is_valid_unit(u)`, `normalize_unit(u)`

### 4.22 `tz_utils.py` — `local_now() → datetime` (Asia/Karachi)

---

## 5. API Endpoint Catalog (Use Cases)

Grouped by feature. Format: `METHOD path` — role — purpose.

### 5.1 Auth & Users
- `POST /api/auth/login` — public — issue JWT
- `POST /api/signup` — public — register (pending admin approval)
- `GET /api/admin/pending-users` — Admin — list unapproved users
- `POST /api/admin/approve-user/{user_id}` — Admin — approve user
- `PATCH /api/admin/users/{user_id}/role` — Admin — change role
- `PUT /api/users/update-profile` — any staff — update own profile
- `PUT /api/users/change-password` — any staff — change own password

### 5.2 AI Chat & Feedback
- `POST /api/chat` — any staff — **main NLU entry** (intent routing → HITL preview)
- `POST /api/execute-action` — Sales+ — execute a confirmed HITL action
- `POST /api/upload-receipt` — Sales+ — OCR receipt → extracted items
- `GET /api/chat/history/{session_id}` — any staff — chat history
- `POST /api/chat/feedback` — any staff — thumbs-down feedback
- `GET /api/chat/feedback/stats` — Admin — feedback analytics

### 5.3 Data Read & Dashboard
- `GET /api/data/{table}` — any staff — generic table read (whitelisted)
- `GET /api/dashboard-stats` — any staff — dashboard aggregates
- `GET /api/inventory/alerts` — any staff — low-stock/expiry alerts
- `GET /api/raw-materials/alerts` — any user — raw-material alerts
- `GET /api/units` — (open) — valid units list
- `GET /api/health`, `GET /api/health/db`, `GET /api/health/llm` — health checks

### 5.4 Sales & CRM
- `GET /api/customers` — Sales+ — list customers
- `POST /api/customers` — Sales+ — create
- `PATCH /api/customers/{customer_id}` — Sales+ — update
- `DELETE /api/customers/{customer_id}` — Admin — delete
- `GET /api/invoices/{filename}` — Sales+ — download invoice PDF

### 5.5 Finance & Reports
- `GET /api/finance/profit-report` — Finance — sales with cost + profit
- `GET /api/reports/top-products` — Finance — top products by revenue
- `POST /api/reports/generate` — Finance — generate report (P&L etc.)
- `GET /api/reports/{filename}` — Finance — download report PDF

### 5.6 HR
- `GET /api/hr/employee/{employee_id}` — any staff — employee detail
- `POST /api/hr/employee` — Admin — create employee
- `PATCH /api/hr/employee/{employee_id}` — Admin — update employee
- `GET /api/hr/attendance` — HR-read — attendance (by date)
- `POST /api/hr/attendance/mark` — Manager — mark attendance
- `GET /api/admin/approved-leaves` — HR-read — approved leaves

### 5.7 Executive KPIs
- `GET /api/executive/kpis` — Finance — KPI snapshot (range=week/month)
- `GET /api/executive/kpis/trend` — Finance — KPI trend
- `GET /api/executive/summary` — Finance — AI executive summary (cached)
- `POST /api/executive/summary/regenerate` — Admin — force regenerate

### 5.8 Production (Manufacturing)
- `GET /api/production/kpis` — Manager — production KPIs
- `GET /api/production/batches` — Manager — list batches (status filter)
- `GET /api/production/batches/{batch_id}` — Manager — batch detail
- `POST /api/production/batches` — Manager — create batch (+ optional cost_override)
- `PATCH /api/production/batches/{batch_id}/status` — Manager — advance status (**FINISHED = automation**)
- `GET /api/production/bom` — Manager — BOM rules
- `POST /api/production/bom` — Admin — create BOM rule
- `DELETE /api/production/bom/{bom_id}` — Admin — delete BOM rule
- `GET /api/production/cost-config/universal` — any staff — universal cost config
- `PUT /api/production/cost-config/universal` — Admin — update universal config
- `GET /api/production/cost-config/{product_sku}` — Manager — product cost config
- `POST /api/production/cost-config` + `PUT /api/production/cost-config/{product_sku}` — Admin — upsert product config
- `GET /api/production/batch/{batch_id}/cost` — Manager — batch cost breakdown

### 5.9 Supply Chain (SCM)
- `GET /api/scm/kpis` — Manager — SCM KPIs
- `GET /api/scm/vendors` — Manager — list vendors
- `GET /api/scm/vendors/{vendor_id}` — Manager — vendor detail
- `POST /api/scm/vendors` — Admin — create vendor
- `PATCH /api/scm/vendors/{vendor_id}` — Admin — update vendor
- `DELETE /api/scm/vendors/{vendor_id}` — Admin — soft-delete vendor
- `POST /api/scm/vendors/{vendor_id}/email-test` — Admin — send test email
- `GET /api/scm/email-status` — any staff — Brevo config status
- `GET /api/scm/purchase-orders` — Finance — list POs
- `GET /api/scm/purchase-orders/{po_id}` — Finance — PO detail
- `POST /api/scm/purchase-orders` — Manager — create PO
- `PATCH /api/scm/purchase-orders/{po_id}/status` — Manager — advance PO (**SENT=email, RECEIVED=restock**)
- `GET /api/scm/forecast` — Manager — reorder forecast
- `POST /api/scm/auto-reorder` — Admin — trigger auto-reorder scan

### 5.10 Audit
- `GET /api/audit-log` — Admin — immutable audit trail (filters)

---

## 6. Key Sequence Flows (Sequence Diagrams)

### 6.1 Natural-language command → confirmed write (the core flow)
```
User → POST /api/chat {message}
  main.chat_endpoint → app.handle_chat → chat_engine.process_chat
     → heuristic routers (fast path) OR database_agent.generate_database_action (LLM)
     → intent classified:
        • read_db  → db_utils.execute_read_db / execute_advanced_query → data returned
        • modify_db→ app._dispatch_chat builds HITL preview (payload+response)
        • chat     → plain text reply
  ← response {intent, payload, response}
[Frontend renders HITL confirmation card]
User confirms → POST /api/execute-action {payload}
  main.execute_confirmed → hitl_ui.validate_action_payload
     → database_execution.execute_single_action
        → mutate table + audit_service.write_audit + live_cache.refresh
  ← {ok, message}
```

### 6.2 Sale (with profit) — "sell 2 belt at 40"
```
process_chat → intent=modify_db, target=sale_records
app._dispatch_chat → database_execution.preview_sale(item, qty, unit_price=40, disc, tax)
   → looks up InventoryItem, computes cost_price (COGS or unit_cost), sell_price=40,
     subtotal/discount/tax/grand_total, profit_amount, profit_margin, selling_below_cost
   → payload.sale_preview attached (profit card)
User confirms → execute_action → execute_single_action → execute_sale_cascade
   → _deduct_inventory_fifo (oldest/expiring batch first)
   → INSERT SaleRecord (unit_price, cost_price, profit_amount, grand_total)
   → INSERT FinanceEntry (REVENUE)
   → invoice_service.generate_invoice_pdf
   → audit_service.write_audit (SALE_RECORDED)
```

### 6.3 Production batch FINISHED (costing automation)
```
PATCH /api/production/batches/{id}/status {status: FINISHED}
  production_service.update_batch_status  [single transaction]
   → validate BOM exists
   → _deduct_inventory_fifo raw materials (per BOM × quantity_to_produce)
   → add finished goods to inventory_items
   → cost_service.compute_and_apply_batch_cost(batch, session)
        → get_effective_cost_config (batch→product→universal)
        → compute_direct_material_cost (BOM)
        → total_cost_per_unit, selling_price = cost × (1+margin) or fixed
        → UPDATE inventory_items.selling_price / cost_of_goods_sold / profit_margin_pct
        → INSERT BatchCostBreakdown (config_source)
   → batch.status=FINISHED, finished_at=now
   → audit (BATCH_FINISHED) → commit
```

### 6.4 Purchase Order lifecycle
```
POST /api/scm/purchase-orders → create_purchase_order (status=DRAFT)
PATCH .../status {SENT} → update_po_status
   → if vendor.email_enabled & contact_email: email_service.send_po_email (Brevo)
   → persist email_sent / email_sent_at / email_error
PATCH .../status {RECEIVED} → update_po_status
   → execute_inventory_upsert (restock target_table)
   → INSERT FinanceEntry (EXPENSE, Procurement)
   → audit (PO_RECEIVED) → commit
Scheduler → scm_service.run_auto_reorder → scan low stock → create DRAFT POs (is_auto_generated)
```

### 6.5 Monthly payroll
```
(chat or endpoint) → payroll_service.execute_monthly_payroll(month, year, session)
   → for each active employee: base_salary − attendance/unpaid-leave deductions = net pay
   → INSERT FinanceEntry (EXPENSE) per employee
   → audit (PAYROLL_RUN) → commit → summary
```

### 6.6 Receipt OCR ingestion
```
POST /api/upload-receipt {image} → app.run_ocr (RobustReceiptExtractor / LayoutLMv3)
   → app.run_agent → normalise → line items → HITL inventory preview
   → user confirms → execute_batch_inventory
```

---

## 7. Enumerations & Constant Sets (for diagram notes)

| Set | Values |
|-----|--------|
| **User roles** | Admin, Manager, Cashier, Accountant |
| **Batch status** | PENDING → ASSEMBLING → QC → FINISHED |
| **PO status** | DRAFT → SENT → RECEIVED / CANCELLED |
| **Finance entry_type** | REVENUE, EXPENSE |
| **Attendance status** | Present, Absent, Late, Leave |
| **Leave status** | Pending, Approved, Rejected |
| **Chat role** | user, assistant |
| **Chat intents** | read_db, modify_db, chat (+ production_pending, clarification) |
| **cost config_source** | universal, product, batch |
| **target_table (writes)** | inventory_items, raw_materials |
| **AuditAction** | INVENTORY_ADD/UPDATE/DEDUCT_FIFO/DELETE, SALE_RECORDED, FINANCE_ENTRY_CREATED, EMPLOYEE_CREATED/UPDATED/DEACTIVATED, ATTENDANCE_MARKED, LEAVE_REQUESTED, LEAVE_STATUS_CHANGED, PAYROLL_RUN, BATCH_CREATED/STATUS_CHANGED/FINISHED, VENDOR_CREATED/UPDATED, PO_CREATED/STATUS_CHANGED/RECEIVED, USER_APPROVED/CREATED |
| **VALID_UNITS** | pcs, kg, g, ton, m, m², m³, L, mL, gal, ft, inch, box, pack, dozen, pair, roll, sheet, bag, bundle |

---

## 8. Notes for Diagram Authors

- **ERD**: 19 tables in §3. Draw the 9 hard FKs solid and the 5 soft refs dashed (§3.20). SKU-based
  links (BOM ↔ inventory/raw_materials) are logical, not DB-enforced, because `sku` is non-unique.
- **Class diagram**: model classes (§3) as data classes; service modules (§4) as `<<service>>`
  components. `database_execution`, `cost_service`, `scm_service`, `production_service` are the
  write-side; `db_utils`, `executive_service`, `finance_service` are read-side.
- **Use-case diagram**: 4 human actors (§2.1) + a System/Scheduler actor. Group use cases by §5
  sections (Auth, Chat, Sales/CRM, Finance, HR, Executive, Production, SCM, Audit).
- **Sequence diagrams**: §6 gives 6 ready-to-draw flows. The chat→HITL→execute loop (§6.1) is the
  signature interaction; the rest are domain automations.
- **Central invariant**: every money/stock/HR mutation goes through a service that also calls
  `audit_service.write_audit`, and user-initiated writes always pass through the HITL confirm step.
