# SmartBiz AI

SmartBiz AI is an intelligent ERP platform built with FastAPI, React, and PostgreSQL that streamlines small and medium enterprise operations. It combines LayoutLMv3 and EasyOCR-powered receipt processing with a conversational text-to-SQL interface to automate inventory tracking, sales, HR, payroll, finance, supply chain workflows, and business reporting.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 19 + Vite + Tailwind CSS + Zustand + react-router v7 |
| Backend | FastAPI + SQLModel + PostgreSQL (+ pgvector) |
| Auth | JWT (python-jose) + bcrypt; role derived from department |
| AI / OCR | LayoutLMv3 (fine-tuned), EasyOCR, HuggingFace Inference API |
| LLM | Qwen 2.5 7B Instruct (via HuggingFace Router) — single routing call, temperature 0.0 |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384-dim, local CPU) |

## Latest updates

- **Database-level constraints** — added stronger DB schema validation to enforce integrity and prevent invalid writes.
- **Complete audit log** — implemented full event capture, persistent audit storage, and frontend audit log display.
- **Production module fixes** — corrected production batch lifecycle handling, BOM/raw-material deductions, and finished goods posting.

## Features

- **Receipt OCR Pipeline** — Upload a receipt image → LayoutLMv3 extracts line items, totals, store name, and date → AI maps to ERP tables → Human-in-the-loop confirmation before committing
- **AI Chat Agent** — Natural language queries and commands over all ERP data (inventory, sales, finance, HR, production). The single Qwen call only classifies intent into JSON; all aggregation/SQL runs in Python, never the LLM
- **Live data grounding** — Every chat prompt is grounded with a bounded sample of real entity names (products, employees, customers) so the assistant can't invent data; a write-triggered in-memory cache (`live_cache.py`) keeps this fresh with no per-request DB cost
- **Long-term memory** *(optional, needs pgvector)* — Preferences, corrections, and recurring patterns are embedded and stored in `chat_memories`; relevant memories are retrieved into future prompts. Degrades gracefully to grounding-only if pgvector/embeddings are unavailable
- **Inventory Management** — Low-stock alerts, expiry tracking, batch-level FIFO cost management
- **Raw Materials** — A genuinely separate `raw_materials` table (own schema: supplier, lead time, material grade) with its own page, API, and FIFO logic; chat asks Finished Good vs Raw Material when adding an item
- **Production & Manufacturing** — Bill-of-Materials (BOM) + production batches with a lifecycle (PENDING → ASSEMBLING → QC → FINISHED); the FINISHED transition atomically deducts raw materials (FIFO), adds finished goods to inventory, and books a Production expense
- **Finance Reporting** — P&L statements, top products, expense breakdown (PDF export)
- **HR & Payroll** — Employee records, attendance, leave management, automated monthly payroll calculation
- **Auth & Admin** — JWT-protected endpoints, admin-only actions (RBAC), user approvals

## Project Structure

```
FYP/
├── receipt_ocr/               # FastAPI backend
│   ├── main.py                # API gateway (all endpoints)
│   ├── app.py                 # OCR + chat orchestration (handle_chat, HITL previews)
│   ├── auth_middleware.py     # JWT create/verify + get_current_user / require_admin
│   ├── database_agent.py      # SQLModel schemas (incl. RawMaterial, BOMItem, ProductionBatch) + LLM agent
│   ├── database_execution.py  # Transactional writes + FIFO (inventory_items & raw_materials)
│   ├── chat_engine.py         # Conversational AI layer (single Qwen routing call + prompt)
│   ├── db_utils.py            # Read queries, grounding samples, alerts, allowlist
│   ├── live_cache.py          # Thread-safe in-memory grounding cache (write-triggered refresh)
│   ├── embedding_service.py   # Lazy MiniLM embedding singleton (graceful fallback)
│   ├── memory_service.py      # chat_memories read/write (pgvector) + store heuristics
│   ├── production_service.py  # BOM + production batches + FINISHED automation
│   ├── finance_service.py / payroll_service.py / invoice_service.py  # domain services
│   ├── robust_inference.py    # LayoutLMv3 inference pipeline
│   ├── train_layoutlm.py      # LayoutLMv3 fine-tuning script
│   ├── setup_pgvector.py      # ONE-TIME: create pgvector ext + chat_memories table
│   ├── migrate_raw_materials.sql  # ONE-TIME (manual, 3-step): move BOM raw materials out of inventory
│   ├── migrate_db.py          # Additive ALTER TABLE manifest (does NOT create tables)
│   ├── smartbiz_layoutlmv3_model/  # Fine-tuned model weights (not in git)
│   ├── .env                   # Local secrets (not in git)
│   ├── .env.example           # Template — copy to .env and fill in values
│   └── requirements.txt
│
└── smartBiz_FrontEnd/         # React + Vite frontend
    ├── src/
    │   ├── pages/             # Receipts, Chat, Dashboard, Auth, Modules (Production, RawMaterials, Attendance, …)
    │   ├── stores/            # Zustand state (pipeline, chat, data, auth)
    │   ├── services/api.js    # Fetch wrappers + JWT Authorization header + 401 handling
    │   └── components/        # Shared UI + Layout (Sidebar, TopBar)
    ├── .env.local             # Local env (not in git)
    ├── .env.example           # Template
    └── package.json
```

> **Database tables** are created by `init_db()` (`SQLModel.metadata.create_all`, additive) on
> app startup — no separate migration is needed for new tables. `migrate_db.py` only adds columns
> to existing tables. `chat_memories` (memory layer) is created by `setup_pgvector.py`.

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- PostgreSQL 14+
- CUDA-capable GPU recommended for OCR (CPU works but is slower)

### 1 — Backend

```bash
cd receipt_ocr

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows PowerShell
# source venv/bin/activate           # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env               # Windows
# cp .env.example .env              # macOS / Linux
# Edit .env and set DATABASE_URL, HF_API_KEY, and a real SECRET_KEY (JWT signing)
# Generate a SECRET_KEY:  python -c "import secrets; print(secrets.token_hex(32))"

# Apply additive column migrations to existing tables (new tables auto-create on startup)
python migrate_db.py

# Start the API server (init_db() creates any missing tables on startup)
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

#### Optional — long-term memory (pgvector)

The chat memory layer is optional; chat works without it (grounding-only). To enable it:

```bash
# 1. Install the pgvector EXTENSION into your PostgreSQL server (not a pip package):
#    Windows: via StackBuilder, or copy the prebuilt vector.dll + vector.control/.sql
#             into the PG lib/ and share/extension/ folders, then restart PostgreSQL.
# 2. Create the extension + chat_memories table, then review the output:
python setup_pgvector.py
# 3. Once confirmed, remove the one-time script:
python setup_pgvector.py --self-destruct
```

The embedding model (`all-MiniLM-L6-v2`, ~80 MB) downloads automatically on first use.

### 2 — Frontend

```bash
cd smartBiz_FrontEnd

# Install dependencies
npm install

# Configure environment
copy .env.example .env.local         # Windows
# cp .env.example .env.local        # macOS / Linux
# Edit .env.local: set VITE_API_BASE=http://localhost:8000

# Start dev server
npm run dev
```

Open http://localhost:5173 in your browser.

## Environment Variables

### Backend (`receipt_ocr/.env`)

| Variable | Description | Example |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql+psycopg2://postgres:password@localhost:5432/smartbiz_ai` |
| `HF_API_KEY` | HuggingFace API token (get from https://huggingface.co/settings/tokens) | `hf_xxxxxxxxxxxx` |
| `SECRET_KEY` | JWT signing secret — **set a real value** (the default is dev-only) | `python -c "import secrets; print(secrets.token_hex(32))"` |
| `PORT` | API server port | `8000` |
| `APP_ENV` | `development` or `production` | `development` |

> ⚠️ `receipt_ocr/.env` holds real secrets (DB password, `HF_API_KEY`, `SECRET_KEY`). Make sure it is
> gitignored before committing — never commit `.env`.

### Frontend (`smartBiz_FrontEnd/.env.local`)

| Variable | Description | Example |
|----------|-------------|---------|
| `VITE_API_BASE` | Backend API base URL | `http://localhost:8000` |

## Training the Model

To fine-tune LayoutLMv3 on your own receipt data:

```bash
cd receipt_ocr
.\venv\Scripts\Activate.ps1

python train_layoutlm.py \
  --base-model      "./smartbiz_layoutlmv3_model" \
  --train-image-dir "D:\dataset\train\image" \
  --train-json-dir  "D:\dataset\train\json" \
  --dev-image-dir   "D:\dataset\dev\image" \
  --dev-json-dir    "D:\dataset\dev\json" \
  --kaggle-base     "D:\FYP\archive (3)" \
  --output-dir      "./smartbiz_layoutlmv3_model" \
  --learning-rate   1e-5 \
  --epochs          30 \
  --early-stopping-patience 5
```

## API Reference

All endpoints except `/api/auth/login`, `/api/signup`, and `/api/health` require a
`Authorization: Bearer <token>` header. Admin-only routes additionally require an Admin role.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/login` | Authenticate → returns `access_token` (JWT) |
| POST | `/api/signup` | New user registration (pending admin approval) |
| POST | `/api/upload-receipt` | Full OCR + agent pipeline |
| POST | `/api/chat` | AI chat with ERP context (grounding + memory) |
| POST | `/api/execute-action` | Commit a HITL-confirmed payload to the DB |
| GET | `/api/data/{table}` | List rows from an allowlisted table (incl. `raw_materials`) |
| GET | `/api/dashboard-stats` | KPI metrics |
| GET | `/api/inventory/alerts` | Low-stock and expiry alerts (finished goods) |
| GET | `/api/raw-materials/alerts` | Low-stock and expiry alerts (raw materials) |
| GET | `/api/reports/top-products` | Top products by revenue |
| GET/POST | `/api/production/kpis` · `/batches` · `/bom` | Production KPIs, batches, BOM rules |
| PATCH | `/api/production/batches/{id}/status` | Advance batch status (FINISHED runs the automation) · admin |
| GET | `/api/admin/pending-users` | Pending user approvals · admin |

## License

MIT


