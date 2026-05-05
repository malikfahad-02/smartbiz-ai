# SmartBiz AI

An AI-powered ERP system that automates receipt processing, inventory management, payroll, and business reporting through a conversational interface.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18 + Vite + Tailwind CSS + Zustand |
| Backend | FastAPI + SQLModel + PostgreSQL |
| AI / OCR | LayoutLMv3 (fine-tuned), EasyOCR, HuggingFace Inference API |
| LLM | Qwen 2.5 7B Instruct (via HuggingFace Router) |

## Features

- **Receipt OCR Pipeline** — Upload a receipt image → LayoutLMv3 extracts line items, totals, store name, and date → AI maps to ERP tables → Human-in-the-loop confirmation before committing
- **AI Chat Agent** — Natural language queries and commands over all ERP data (inventory, sales, finance, HR)
- **Inventory Management** — Low-stock alerts, expiry tracking, batch-level cost management
- **Finance Reporting** — P&L statements, top products, expense breakdown (PDF export)
- **HR & Payroll** — Employee records, attendance, leave management, automated monthly payroll calculation
- **Admin Panel** — User approvals, access control, audit trails

## Project Structure

```
FYP/
├── receipt_ocr/               # FastAPI backend
│   ├── main.py                # API gateway (all endpoints)
│   ├── app.py                 # OCR + agent orchestration
│   ├── database_agent.py      # SQLModel schemas + LLM agent
│   ├── chat_engine.py         # Conversational AI layer
│   ├── robust_inference.py    # LayoutLMv3 inference pipeline
│   ├── dataset_prep.py        # Training data preparation
│   ├── train_layoutlm.py      # LayoutLMv3 fine-tuning script
│   ├── smartbiz_layoutlmv3_model/  # Fine-tuned model weights (not in git)
│   ├── .env                   # Local secrets (not in git)
│   ├── .env.example           # Template — copy to .env and fill in values
│   └── requirements.txt
│
└── smartBiz_FrontEnd/         # React + Vite frontend
    ├── src/
    │   ├── pages/             # Receipts, Chat, Dashboard, Modules, Auth
    │   ├── stores/            # Zustand state (pipeline, chat, data, auth)
    │   ├── services/api.js    # Fetch wrappers for all backend endpoints
    │   └── components/        # Shared UI components
    ├── .env.local             # Local env (not in git)
    ├── .env.example           # Template
    └── package.json
```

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
# Edit .env and set DATABASE_URL, HF_API_KEY

# Run database migrations
python migrate_db.py

# Start the API server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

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
| `PORT` | API server port | `8000` |
| `APP_ENV` | `development` or `production` | `development` |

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

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload-receipt` | Full OCR + agent pipeline |
| POST | `/api/chat` | AI chat with ERP context |
| POST | `/api/execute-action` | Commit HITL-confirmed payload to DB |
| GET | `/api/dashboard-stats` | KPI metrics |
| GET | `/api/inventory/alerts` | Low-stock and expiry alerts |
| GET | `/api/reports/top-products` | Top products by revenue |
| POST | `/api/login` | User authentication |
| POST | `/api/register` | New user registration |

## License

MIT
