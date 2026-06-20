# SmartBiz AI — Implementation Report
### Models, Modules, and Components Actually Implemented

> This report documents what is **actually built and present in the codebase** (`receipt_ocr/` backend + `smartBiz_FrontEnd/` frontend), based on a direct source-code audit. It is intended as an accurate technical reference for the FYP documentation and viva.

---

## 1. Technology Stack (as implemented)

| Layer | Technology | Notes |
|---|---|---|
| Frontend | React 19 + Vite, Zustand, React Router 7, Recharts, Framer Motion, react-hot-toast, react-dropzone, react-markdown, jsPDF | SPA |
| Backend | Python + FastAPI, Uvicorn | REST gateway |
| ORM | SQLModel (SQLAlchemy core) | typed models, parameterized SQL |
| Database | PostgreSQL | `postgresql+psycopg2` driver |
| OCR | EasyOCR + OpenCV | text detection + preprocessing |
| Document AI | LayoutLMv3 (fine-tuned) via HuggingFace Transformers | receipt entity extraction |
| LLM | Qwen 2.5-7B-Instruct via HuggingFace router (`openai` client) | intent routing + receipt→DB agent |
| Auth crypto | bcrypt | password hashing |
| PDF | ReportLab / fpdf2 | invoices & reports |

> **Correction vs. thesis:** The system does **not** use LangChain, Firebase, or Tesseract, and the LLM does **not** generate raw SQL. These appear in the thesis but not in the code (see §6).

---

## 2. AI / ML Models Implemented

### 2.1 LayoutLMv3 — Receipt Entity Extraction (fine-tuned)
- **Model:** `microsoft/layoutlmv3-base`, fine-tuned and stored locally in `receipt_ocr/smartbiz_layoutlmv3_model/`.
- **Type:** Token classification (multimodal: text + layout/bbox + image).
- **Label schema (9 labels, BIO):** `PRODUCT`, `QUANTITY`, `UNIT_PRICE`, `ITEM_TOTAL` (plus aliases mapped to these, and optional `STORE_NAME` / `DATE` / `GRAND_TOTAL` for retrained variants).
- **Loaded via:** `LayoutLMv3ForTokenClassification` + `LayoutLMv3Processor(apply_ocr=False)` in `robust_inference.py` (`RobustReceiptExtractor`).
- **Runtime:** Lazy singleton (`get_extractor()` in `app.py`), GPU if available else CPU.
- **Training pipeline present:** `train_layoutlm.py`, `dataset_prep.py`, `audit_training_data.py`, dataset under `layoutlm_dataset/`, checkpoints under `smartbiz_layoutlmv3_model/checkpoint-*`.

### 2.2 EasyOCR — Text Detection & Recognition
- **Model:** EasyOCR (`en`), deep-learning OCR.
- **Role:** Produces words + 4-point bounding boxes that feed LayoutLMv3.
- **Preprocessing (classical CV, OpenCV):** grayscale → CLAHE contrast → adaptive Gaussian threshold → morphological dilation; runs OCR on both raw and preprocessed image and keeps whichever yields more confident detections.

### 2.3 Qwen 2.5-7B-Instruct — LLM (used in two roles)
- **Model:** `Qwen/Qwen2.5-7B-Instruct`, served through the HuggingFace router (`https://router.huggingface.co/v1`) using the **OpenAI-compatible client** (`openai` package).
- **Role A — Conversational Intent Router** (`chat_engine.py` → `process_chat`): classifies a natural-language message into `chat` / `read_db` / `modify_db` / `open_form` and emits **structured JSON** (table + search term + structured query payload). Temperature ≈ 0.1.
- **Role B — Receipt→Database Agent** (`database_agent.py` → `generate_database_action`): maps OCR JSON to typed `INSERT`/`UPDATE`/`DELETE` action payloads, with a priority-weighted schema router so the model only sees relevant tables.
- **Key design point:** the LLM never executes SQL. It returns intent/payload JSON; the backend builds **parameterized** SQL. This is safer than raw NL-to-SQL.

### 2.4 bcrypt — Password Hashing
- `get_password_hash()` / `verify_password()` in `database_agent.py`, default cost factor (12).

> **Declared but NOT used:** `sentence-transformers`, `faiss-cpu`, `langchain`, `streamlit` appear in `requirements.txt` but are not imported anywhere in the running code.

---

## 3. AI Pipelines (end-to-end flows implemented)

### 3.1 OCR Receipt Pipeline
`Image upload → EasyOCR (+OpenCV preprocess) → normalize bboxes → LayoutLMv3 token labels → spatial clustering → line items + grand total → Qwen agent normalizes to batch payload → HITL confirmation → DB commit`
- Implemented in `robust_inference.py`, `app.py` (`run_ocr`, `run_agent`), `main.py` (`/api/upload-receipt`).
- **Robustness features:** strict single-number float parsing (rejects digit concatenation), Y-axis cutoff to drop footer totals, heuristic header (store/date) extraction, spatial fallback when the model finds no products, graceful fallback to OCR-direct payload when the LLM is unavailable.

### 3.2 Conversational AI Pipeline
`User message → Qwen intent router → {chat | read_db | modify_db | open_form | special_action} → backend executes (safe read / HITL write / report) → response + optional table/PDF`
- Implemented in `chat_engine.py`, `app.py` (`handle_chat`), `main.py` (`/api/chat`).
- **Regex heuristic fallbacks** route common commands when the LLM API is down (read routing, modify routing, schema-protection block, greetings).
- Persistent chat history in `chat_messages` with a 48-hour TTL.

---

## 4. Backend Modules Implemented (`receipt_ocr/`)

| File | Responsibility |
|---|---|
| `main.py` | FastAPI gateway; ~23 REST endpoints; CORS; lifespan DB init |
| `app.py` | Stateless orchestration (OCR → agent → chat → execute) |
| `robust_inference.py` | EasyOCR + LayoutLMv3 extraction pipeline |
| `database_agent.py` | SQLModel table definitions, DB engine, schema router, Qwen receipt agent, auth hashing, chat-history helpers |
| `chat_engine.py` | LLM intent router + regex heuristic fallbacks + system prompt |
| `database_execution.py` | Transactional executor: FIFO deduction, sales cascade, upserts, UPDATE/DELETE, advanced queries |
| `db_utils.py` | Schema-safe reads, date-range WHERE builder, low-stock & expiry alerts |
| `hitl_ui.py` | Server-side payload validation/sanitization for confirmed actions |
| `payroll_service.py` | Monthly payroll with attendance/leave deductions + finance cascade |
| `finance_service.py` | Profit & Loss generation, top products |
| `invoice_service.py` | Sales invoice PDF generation |
| `report_pdf_service.py` | Generic table → PDF report |
| `admin_service.py` | Approved-leave list, profile update, password change |
| `tz_utils.py` | Timezone-aware `local_now()` |
| `migrate_db.py`, `schema_dump.py` | DB utilities |
| `train_layoutlm.py`, `dataset_prep.py`, `audit_training_data.py` | LayoutLMv3 training/data tooling |

### 4.1 REST API Endpoints (implemented in `main.py`)
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/upload-receipt` | OCR → agent → pending action |
| POST | `/api/chat` | Conversational assistant |
| GET | `/api/chat/history/{session_id}` | Last-48h chat history |
| POST | `/api/execute-action` | Commit confirmed HITL payload |
| GET | `/api/data/{table}` | Read ERP table (allowlisted) |
| GET | `/api/inventory/alerts` | Low-stock + expiry alerts |
| GET | `/api/dashboard-stats` | KPIs, sales trend, expense/inventory charts |
| POST | `/api/auth/login` | Login (bcrypt verify) |
| POST | `/api/signup` | Register (first user = Admin) |
| GET | `/api/admin/pending-users` | List pending approvals |
| POST | `/api/admin/approve-user/{id}` | Approve user |
| GET | `/api/admin/approved-leaves` | Employees on leave today |
| GET | `/api/hr/employee/{id}` | Employee detail |
| PATCH | `/api/hr/employee/{id}` | Update employee |
| GET | `/api/hr/attendance` | Daily attendance (all active staff) |
| POST | `/api/hr/attendance/mark` | Bulk mark attendance |
| GET | `/api/customers` | List customers |
| GET | `/api/invoices/{filename}` | Download invoice PDF |
| GET | `/api/reports/top-products` | Top products by revenue |
| GET | `/api/reports/{filename}` | Download report PDF |
| POST | `/api/reports/generate` | Table → PDF |
| PUT | `/api/users/update-profile` | Update profile |
| PUT | `/api/users/change-password` | Change password |
| GET | `/api/health` | Health check |

---

## 5. Functional / ERP Modules Implemented

| # | Module | Status | Implemented capabilities |
|---|---|---|---|
| 1 | **Inventory Management** | ✅ | CRUD, batch tracking, expiry dates, FIFO, auto-SKU, case-insensitive + plural-aware lookup, low-stock & expiry alerts, upsert (accumulate qty) |
| 2 | **Sales** | ✅ (chat/HITL-driven) | Server-authoritative pricing (subtotal, discount, tax, grand total), FIFO multi-batch deduction, auto finance sync, invoice PDF, customer auto-create |
| 3 | **Finance** | ✅ | Revenue/expense ledger, expense categories, P&L report, dashboard aggregation |
| 4 | **HR** | ✅ | Employee CRUD, attendance (per-date, all-active visible via LEFT JOIN), leave requests, monthly payroll with deductions |
| 5 | **CRM (Customers)** | ✅ | Customer master, list, auto-create on sale |
| 6 | **Authentication** | ⚠️ Partial | Signup/login, bcrypt, admin-approval workflow — **but no token/session and no backend authorization** (see §6) |
| 7 | **Smart OCR / Document Processing** | ✅ | Receipt image upload, full extraction pipeline, HITL confirmation |
| 8 | **AI Assistant (Chat)** | ✅ | NL intent routing, DB read/modify, special actions (payroll, P&L), PDF-of-last-result, persistent history |
| 9 | **Dashboard** | ✅ | Live KPIs, 7-day sales trend, expense breakdown, top inventory, recent activity |
| 10 | **Reporting** | ✅ | Read results → PDF; payroll/P&L PDFs; downloadable |

---

## 6. Database Schema Implemented (SQLModel → PostgreSQL)

| Table | Purpose |
|---|---|
| `inventory_items` | Stock, cost, reorder level, batch number, expiry |
| `sale_records` | Sales (one item/row), pricing breakdown, FK to inventory & customer, PDF filename |
| `finance_entries` | Revenue/expense ledger, expense category |
| `hr_employees` | Employee master, salary, base_salary, is_active |
| `attendance_logs` | Per-day attendance status |
| `leave_requests` | Leave with paid flag and status |
| `users` | Auth accounts, department/role, approval flag |
| `customers` | CRM master |
| `chat_messages` | Conversation history (48h TTL) |

---

## 7. Frontend Modules Implemented (`smartBiz_FrontEnd/src/`)

**Pages:** Auth (`LoginPage`, `SignUpPage`), `DashboardPage`, Receipts (`ReceiptsPage`, `UploadZone`, `ProcessingView`, `HITLConfirmation`, `CommittedView`), Chat (`ChatPage`, `ChatInput`, `ChatMessage`, `FormTriggerModal`), Modules (`ModulePage` for inventory/sales/finance/hr/customers, `AttendancePage`), `AIDashboardPage`.

**Layout/UI:** `Layout`, `Sidebar`, `TopBar`, `SettingsSidebar`, plus `Badge`, `Button`, `Modal`, `Skeleton`, `ErrorBoundary`.

**State (Zustand stores):** `authStore`, `chatStore`, `dataStore`, `pipelineStore`.

**Service layer:** `services/api.js` (typed fetch wrappers for all backend endpoints).

**Routing:** protected routes via `ProtectedRoute` + per-route error boundary.

---

## 8. Known Gaps (documented vs. implemented)

| Thesis claim | Implementation status |
|---|---|
| JWT auth + backend RBAC middleware | ✅ Implemented (Phase A2) — `auth_middleware.py`, `get_current_user`/`require_admin` on protected endpoints, token issued at login, frontend sends `Authorization: Bearer` + 401→logout |
| LangChain agent | ❌ Uses `openai` client → Qwen instead |
| LLM generates SQL (NL→SQL) | ⚠️ Replaced by safer structured-intent + server query builder |
| `AI_Log` table | ❌ Uses `chat_messages` (no SQL logging) |
| OCR confidence 70% threshold branching | ❌ Always routes through HITL review |
| PDF invoice ingestion | ❌ Only image formats handled |
| Barcode scanning | ❌ Not implemented |
| POS cart + payment methods + SaleItem | ⚠️ Sales are chat/HITL-driven, single-item rows |
| Offline POS / sync | ❌ Online only |
| `entry_type` consistency | ✅ Fixed (Phase A1) — all finance writes use `"REVENUE"`/`"EXPENSE"`; LLM prompt corrected from `'INCOME'` |

---

*Generated from a direct audit of the `receipt_ocr/` and `smartBiz_FrontEnd/` source trees.*
