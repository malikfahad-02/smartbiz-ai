# SmartBiz Receipt-OCR — Final Package

A **self-contained package** of the SmartBiz AI receipt-understanding pipeline
(EasyOCR → LayoutLMv3 → structured JSON), assembled after **Round 4** of the CORD migration work.
Everything needed to read, run, and cite the project lives in this one folder: the real training,
evaluation and inference code; the deployable model checkpoints; the four migration reports; and a
notebook that combines the code into ordered, documented cells with live evaluation and inference
runs.

**Generated from:** git branch `main`, commit `676fe6c`, plus the uncommitted Rounds 1–4 working
tree of `d:/FYP/receipt_ocr` (the working-tree state is what actually shipped). This is a **copy** —
nothing in the original repo was moved, modified, or retrained to produce it.

---

## Folder structure

```
smartbiz_receipt_ocr_final/
├── README.md                     ← this file
├── notebooks/
│   └── SmartBiz_Receipt_OCR_Training_and_Inference.ipynb
├── checkpoints/                  ← deployable model files only (no training-state subdirs)
│   ├── layoutlmv3_cord_seed2024_DEPLOYED/   ← THE SHIPPING MODEL
│   ├── layoutlmv3_cord_seed1337/            ← variance evidence
│   ├── layoutlmv3_cord_seed42/              ← variance evidence (Round 1's original deploy)
│   ├── lilt_cord/                           ← LiLT baseline
│   └── ablation_ls01/ ablation_no_aug/ ablation_no_cw/ ablation_plain/
├── sample_images/
│   └── test_00010.png            ← a real CORD test receipt, for the inference demo
├── source/
│   ├── training/    train_layoutlm.py, dataset_prep.py, train_lilt.py, run_experiments.py, audit_training_data.py
│   ├── inference/   robust_inference.py, app.py
│   └── evaluation/  verify_inference.py, verify_gold_tokens.py, ocr_error_rate.py, test_parsing.py, test_wer.py
└── reports/         CORD_MIGRATION_REPORT.md, _V2.md, _V3.md, _V4.md
```

Every file under `source/` is a **verbatim copy** of the real, current `.py` file. Every checkpoint
holds its `model.safetensors` + config + tokenizer + `metrics.json` — enough to load and evaluate,
but **not** the multi-gigabyte `checkpoint-*` optimizer/scheduler subdirs (those are training-resume
state, useless for deployment or the paper, and remain in the working repo). Total package size:
**~3.8 GB**.

### What each part is

- **`notebooks/`** — one notebook, six parts: Setup → Dataset prep → Training → Evaluation →
  Inference demo → Scope & limitations. See "Running the notebook" below.
- **`checkpoints/`** — the trained weights. `..._seed2024_DEPLOYED` is the model the app loads.
- **`source/training/`** — how the models were made. `dataset_prep.py` builds the CORD split (and
  holds the Round 1 §B2 label-mapping fix); `train_layoutlm.py` is the fine-tuning code;
  `train_lilt.py` is the baseline; `run_experiments.py` is the crash-resumable driver for the seed +
  ablation runs; `audit_training_data.py` is a dataset-QA visualiser.
- **`source/inference/`** — the working pipeline. `robust_inference.py` is EasyOCR → LayoutLMv3 →
  `build_receipt_json`; `app.py` is the FastAPI wrapper that serves it.
- **`source/evaluation/`** — the scoring harness: end-to-end (`verify_inference.py`), model-isolated
  (`verify_gold_tokens.py`), OCR error rate (`ocr_error_rate.py`), and two unit suites.
- **`reports/`** — the full experimental narrative across four rounds (see below).

---

## Which checkpoint is deployed, and why

**`layoutlmv3_cord_seed2024_DEPLOYED`** — LayoutLMv3-base fine-tuned on CORD, seed 2024
(validation F1 **0.9829**, test F1 0.9647).

It was selected **on validation F1 only** (Round 3 §3). Three seeds — 42, 1337, 2024 — were trained
with the identical reference configuration; seed 2024 had the highest *validation* F1 (0.9829 vs
0.9812 and 0.9724) and was therefore deployed. The other two seeds are kept in this package as the
variance evidence behind the honest headline figure, the **3-seed mean 0.9686 ± 0.0104** on test.

Selection was deliberately **not** made on test F1. The best *test* score was seed 1337 (0.9805), but
choosing a checkpoint by its test score would be test-set optimisation — it would let the test set
inform a modelling decision and destroy it as an unbiased estimate of generalisation. With a seed
standard deviation of 0.0104 on test F1, the ordering of seeds is within noise anyway, so validation
F1 is the correct, unbiased selection criterion.

The deployed **OCR front-end** is the Round 4 shipping config: preprocessing `clahe`
(grayscale + CLAHE, no hard threshold) with a loosened detector (`low_text=0.3`,
`text_threshold=0.6`), languages `["en","id"]`. Round 4 found the previous hard-binarization
preprocessing was crippling EasyOCR; removing it lifted exact grand-total accuracy from 25/95 to
45/95. All of this is env-overridable (`RECEIPT_MODEL_DIR`, `RECEIPT_OCR_LANGUAGES`,
`RECEIPT_PREPROCESS_MODE`) for rollback without a code edit.

---

## Running the notebook

Open `notebooks/SmartBiz_Receipt_OCR_Training_and_Inference.ipynb` in Jupyter/VS Code with the same
environment the project used (Python 3.14, `torch 2.10.0+cu128`, `transformers 5.3.0`,
`datasets 4.7.0`, `easyocr 1.7.2` — Part 1 prints the live versions). **Run Part 1 first**; it puts
the package's `source/` modules on the path, and the later executed cells depend on it.

**Safe to re-run** (they load an existing checkpoint, they do not train):
- **Part 4 — Evaluation.** The two unit suites and a 5-receipt gold-token slice execute in seconds.
  The full 95-receipt EasyOCR pass is *not* re-run in the notebook; its numbers are quoted from
  `reports/CORD_MIGRATION_REPORT_V4.md` and clearly labelled as recorded results.
- **Part 5 — Inference demo.** Loads `checkpoints/layoutlmv3_cord_seed2024_DEPLOYED/` and runs one
  real receipt (`sample_images/test_00010.png`) end-to-end. The output shown was produced by an
  actual run.

**Would retrain if executed — left unexecuted on purpose** (marked in the notebook):
- **Part 2 — Dataset preparation** (`build_cord_dataset` materialises the CORD split).
- **Part 3 — Training** (`train_layoutlm.py` / `train_lilt.py`). Running Part 3 top-to-bottom with
  **`seed = 2024`** and the config in cell 3.0 reproduces the deployed checkpoint; running it as-is
  would produce a *new* checkpoint, not overwrite the shipped one.

The code cells in Parts 2–3 and the reference cells in Part 4 are the verbatim source, shown for
reading; they carry no output because they were not executed.

---

## The full story — the four migration reports

For the complete experimental history (not just the final artifact), read `reports/` in order:

- **`CORD_MIGRATION_REPORT.md`** (Round 1) — the F1=0 label-collapse root cause, the correctness
  fixes (R-/T- series), and the CORD retrain to val F1 0.9724.
- **`CORD_MIGRATION_REPORT_V2.md`** (Round 2) — full-split evaluation, the LiLT baseline, measured
  WER/CER, the ablation study, 3-seed variance, and the paper-ready scope statement.
- **`CORD_MIGRATION_REPORT_V3.md`** (Round 3) — the OCR-locale hypothesis (**refuted**) and the
  corrected, validation-F1 checkpoint-selection methodology.
- **`CORD_MIGRATION_REPORT_V4.md`** (Round 4) — the OCR failure diagnosis and the preprocessing fix
  that lifted exact grand-total accuracy 25/95 → 45/95, plus the appended §4.1 prose-accuracy pass.

---

## Scope caveat (carried from Round 2 §1)

All precision/recall/F1 figures cover the **ten learned fields** (product name, quantity, unit price,
line-item total, subtotal, tax, service charge, grand total, cash, change). **Store name and date are
not learned** — CORD has no such categories — so they come from a regex + spatial heuristic and their
accuracy has not been measured. In the Part 5 demo, `store_name` and `date` return empty for exactly
this reason. Do not read the F1 numbers as evidence for store-name or date extraction.
