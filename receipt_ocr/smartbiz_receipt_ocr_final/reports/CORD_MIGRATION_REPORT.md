# CORD Migration & Correctness Fixes — Implementation Report

Scope: `robust_inference.py`, `train_layoutlm.py`, `dataset_prep.py`,
`audit_training_data.py`, plus a new `tests/` suite.
Environment: Windows 11, Python 3.14.1, torch 2.10.0+cu128, transformers 5.3.0,
datasets 4.7.0, NVIDIA RTX 3050 6GB.

---

## 1. Headline result

| Metric | Before (9-label checkpoint) | After (CORD, 21-label) |
|---|---|---|
| Validation entity F1 | **0.0000** | **0.9724** |
| Test entity F1 | **0.0000** | **0.9608** |
| Validation precision / recall | 0.0000 / 0.0000 | 0.9662 / 0.9786 |
| Test precision / recall | 0.0000 / 0.0000 | 0.9527 / 0.9690 |
| Generalization gap (val−test F1) | n/a (both 0) | 0.0116 |
| Optimizer steps | 12 | 700 |
| Epochs completed | 6 | 7 (early-stopped, patience 3) |
| Entity types | 4 | 10 |
| Labels | 9 | 21 |
| Training set size | ~14 receipts | 800 receipts (CORD train) |
| Wall-clock training time | — | 29 min (RTX 3050, fp16) |

Per-class test F1 (all ten entities learned, none collapsed to `O`):

| Entity | P | R | F1 | Support |
|---|---|---|---|---|
| PRODUCT_NAME | 0.96 | 0.96 | 0.96 | 287 |
| QUANTITY | 0.98 | 1.00 | 0.99 | 237 |
| UNIT_PRICE | 0.87 | 0.93 | 0.90 | 67 |
| ITEM_TOTAL | 0.97 | 0.97 | 0.97 | 272 |
| SUBTOTAL | 0.94 | 0.94 | 0.94 | 66 |
| TAX | 0.96 | 1.00 | 0.98 | 45 |
| SERVICE_CHARGE | 0.92 | 0.92 | 0.92 | 12 |
| GRAND_TOTAL | 0.92 | 0.98 | 0.95 | 96 |
| CASH | 0.95 | 0.95 | 0.95 | 88 |
| CHANGE | 0.88 | 0.95 | 0.91 | 56 |
| **micro avg** | **0.95** | **0.97** | **0.96** | **1226** |

The previous checkpoint scored `eval_accuracy: 0.0132`. Note this is seqeval's
*entity-level* accuracy, not the ~70% token accuracy quoted in the original brief;
the two are not comparable and the artifact contains only the former.

---

## 2. Root cause: the label collapse

The training set being small was only half the problem. `_map_category_to_entity`
in `dataset_prep.py` resolved categories by substring cascade, ending in
`if "price" in c: return "TOTAL_PRICE"`. That one line mapped

    menu.price, sub_total.subtotal_price, sub_total.tax_price,
    total.total_price, total.cashprice, total.changeprice

all to a **single** `TOTAL_PRICE` tag. Line items and summary rows were therefore
*indistinguishable in the ground-truth labels themselves* — no model trained on
that data could separate them, regardless of size. The cascade also routed
`void_menu.nm` to `PRODUCT_NAME` via its `.nm` test, training voided items as
ordinary products.

Replaced with an exact-match dict keyed on the full dotted category. All six
formerly-collapsed fields are now distinct; `void_menu.*` maps to `O`. Unmapped
categories are tallied and reported at load time rather than silently absorbed.

---

## 3. End-to-end accuracy: model vs OCR

Grand-total accuracy on 11 CORD test receipts (those carrying a
`total.total_price` annotation), scored as within 1% of the printed total:

| Configuration | Exact totals | Summary rows leaked into `line_items` |
|---|---|---|
| Old checkpoint + EasyOCR | 1/11 (9.1%) | 0/11 |
| New CORD checkpoint + EasyOCR | 3/11 (27.3%) | 0/11 |
| **New CORD checkpoint + gold tokens** | **11/11 (100%)** | **0/11** |

The third row isolates the stages: with CORD's gold words/boxes substituted for
EasyOCR and `build_receipt_json` otherwise unchanged, grand-total extraction is
exact on every receipt. **All residual end-to-end error is attributable to the
OCR stage, not to the model or the parsing/clustering layer.** This is train/serve
skew: the model is trained on gold OCR and served on EasyOCR output.

For the audit's specific failure case — a receipt whose true total is 50,000 and
which was previously reported as 145,455 — the new checkpoint returns exactly
**50,000** through the full EasyOCR path (row `#8` of the verification table).

Reproduce with:

```
python tests/verify_inference.py   --model-dir ./smartbiz_layoutlmv3_model_cord --n 12
python tests/verify_gold_tokens.py --model-dir ./smartbiz_layoutlmv3_model_cord --n 12
```

---

## 4. Fix-by-fix summary

| ID | What was wrong | What changed | How verified |
|---|---|---|---|
| R-1 | `logging.basicConfig(DEBUG)` ran at import, forcing DEBUG root logging on the FastAPI process | `basicConfig` moved into `main()`; module attaches `NullHandler` | Test asserts root level unchanged after import; confirmed `import robust_inference` leaves root at WARNING |
| R-2 | EasyOCR ran twice per image unconditionally, ~2× latency | Second pass opt-in via `--dual-ocr` / `RobustReceiptExtractor(dual_ocr=)`; default single-pass | Default path exercised in all inference runs above |
| R-3 | Empty-OCR path returned 4 keys; normal path returned 6 | `_empty_receipt_json()` is now the single source of truth, both paths build from it | Test asserts key sets are identical |
| R-4 | `.replace(",", ".")` before `_strict_parse_float` turned `1,500.50` into 150050 | Pre-pass removed in both fallback functions; raw token passed through | Test asserts `1,500.50`→1500.50 and documents the old 150050 result |
| R-5 | Receipts over 512 subwords silently lost their tail to `"O"` | Truncation detected via highest covered word index; WARNING logged, `truncated` flag in JSON | Flag present and default-False in schema test. **Note:** the brief's proposed check (`len(encoding.word_ids())`) cannot work — under `padding="max_length"` it is always 512 |
| R-6 | `_sanitize_price` was a dead pass-through | Deleted (grep confirmed zero call sites) | Test asserts absence |
| R-9 | `from __future__` preceded the docstring, so `__doc__` was never assigned | Moved after the docstring in both files | `__doc__` now populated |
| T-1 | Unused `prepare_for_layoutlm` import | Removed | — |
| T-2 | Augmentation ran inside `Dataset.map()`, which caches — every epoch replayed one frozen copy despite "on-the-fly" docs | Train split switched to `with_transform`; one long-lived `Random(42)` advances across epochs | Test: 3 epochs produce 3 distinct hashes; old reseeding produces 3 identical ones; same-seed runs reproduce |
| T-3 | `--label-smoothing` was inert — `TrainingArguments` value is read by the stock `compute_loss`, which is fully overridden | Passed into `WeightedLossTrainer.__init__` and applied via `nn.CrossEntropyLoss(label_smoothing=)`; inert argument removed | Recorded in `metrics.json`; plumbing exercised at training start |
| T-4 | Train merge called `concatenate_datasets` unguarded; `Dataset.from_list([])` is schemaless | Single `_merge_split()` helper used by all three merges and by the new CORD path | Test covers empty/full in both directions |
| T-5 | `metrics.json` recorded `global_step` as `epochs_trained` | Split into `epochs_trained` (`state.epoch`) and `optimizer_steps` (`global_step`) | New run records 7.0 and 700; old file said 12 for 6 epochs |
| B1 | No CORD loader | `build_cord_dataset()` loads `naver-clova-ix/cord-v2`, materialises images to `.cord_cache/`, preserves official splits | 800/100/100 loaded; token/bbox/tag lengths and 0–1000 bbox range asserted |
| B2 | Substring cascade collapsed 6 distinct fields into one tag | Exact-match dict + explicit ignore list + miss reporter | All 29 CORD categories have an explicit rule, zero misses; test asserts the 6 fields map to 6 distinct entities |
| B4 | `ENTITY_ALIASES` had no CORD or document-level names | Added `SUBTOTAL`/`TAX`/`SERVICE_CHARGE`/`CASH`/`CHANGE` canonicals plus CORD-style aliases | Alias layer absorbed the schema change with no edits to clustering |
| B5 | Summary rows became line items, inflating totals | Receipt-level fields extracted via the model-label-override pattern (not clustered); spatial fallback vetoes rows carrying a document-level label | Audit case reproduced as a test: totals 60,500 correct, summary rows excluded; 0/11 contamination on real receipts |
| B6 | `audit_training_data.py` kept a divergent copy of the mapping and a 6-entry hardcoded legend | Imports the shared mapping; legend sized from its own list | — |

`python tests/test_parsing.py` — **18/18 pass** (runs with or without pytest).

---

## 5. Defects found during this work that the brief did not list

| Issue | Impact | Resolution |
|---|---|---|
| Emoji in `print()` (`⚠️`, `✅`) | `UnicodeEncodeError` on Windows cp1252 killed the script *before* the CPU warning could print | Replaced with ASCII markers |
| `Trainer._remove_unused_columns` vs `with_transform` | A lazy dataset still reports raw column names, so Trainer found no matching columns and raised | `remove_unused_columns=False`; the transform emits only model inputs |
| `DataCollatorForTokenClassification` | Delegates to `tokenizer.pad()`, which cannot handle LayoutLMv3's `pixel_values` | Replaced with `collate_encoded`; no padding needed since both paths pad to `max_length` |
| `_SKIP_ROW_WORDS` never matched the audit receipt | It holds `"subtotal"` as one token, but OCR emits `"Sub"` + `"Total"` — this is why the bug shipped | Added `_SKIP_ROW_PHRASES` for whole-row matching |
| `_extract_store_or_date` compared raw entity names | Silently matched nothing whenever a checkpoint emitted an alias | Now compares canonically |
| `database_agent.py:64` calls `logging.basicConfig(INFO)` at import | Same anti-pattern as R-1, still hijacks root logging for the backend | **Not fixed** — outside this brief's scope. Recommend the same treatment as R-1 |
| `compute_class_weights` read the encoded split | Would force the whole `with_transform` split through augmentation just to count labels | Now counts raw `ner_tags` — faster and not augmentation-contaminated |

---

## 6. Scope boundaries and limitations

- **CORD has no store-name or date fields.** Its 29 categories cover
  menu / sub_total / total / void_menu only. `STORE_NAME` and `DATE` are absent
  from the new checkpoint's label set and still come from
  `_extract_header_heuristic` at inference time. Any accuracy claim must state
  which fields are model-derived and which are heuristic-derived.
- **CORD spells sub-item fields with dots** (`menu.sub.nm`), not underscores.
- **Locale tax codes cannot be blocklisted.** `PB1 (10%)`, `PPN`, `IGV` and
  similar are unenumerable; only the learned `SUBTOTAL`/`TAX` labels reject them.
  A test documents this boundary explicitly.
- **The heuristic layer is retained**, now marked fallback-only in docstrings.
  With the CORD checkpoint it should fire rarely.
- **OCR is now the accuracy ceiling** (Section 3). Closing the 27% → 100% gap
  means improving OCR or training on EasyOCR output rather than gold tokens —
  the single highest-value next step.
- **The previous checkpoint was not overwritten.** New weights are in
  `smartbiz_layoutlmv3_model_cord/`; `app.py` still loads
  `smartbiz_layoutlmv3_model/`. Switching over is a deliberate one-line change.

---

## 7. Disposition of every audit defect

Addressed: **R-1, R-2, R-3, R-4, R-5, R-6, R-9, T-1, T-2, T-3, T-4, T-5** — see Section 4.

Not addressed, with reasons:

| ID | Reason |
|---|---|
| R-7 | Not included in the task brief; no change attempted. |
| R-8 | Not included in the task brief; no change attempted. |
| R-10 | Not included in the task brief; no change attempted. |
| T-6 | Not included in the task brief; no change attempted. |
| T-7 | Not included in the task brief; no change attempted. |
| T-8 | Not included in the task brief; no change attempted. |

These six were enumerated in `OCR_PIPELINE_ANALYSIS.md` but fell outside the
requested scope. None were silently dropped; none are known to be fixed. They
should be re-triaged against the current code, since several of them describe
behaviour that this work has already altered.

---

## 8. Constraints honoured

- `apply_ocr=False` with EasyOCR as the sole words/boxes source — unchanged.
- `dataloader_num_workers=0` retained; the T-2 seeding scheme depends on the
  deterministic single-process access order it guarantees.
- Existing `log.info` / `log.debug` calls extended, never removed; new logging
  added for document-level fields, truncation, and the summary-row veto.

## 9. Reproduction

```bash
# tests (no pytest dependency)
python tests/test_parsing.py

# training
python train_layoutlm.py --cord-base \
  --output-dir ./smartbiz_layoutlmv3_model_cord \
  --epochs 20 --train-batch-size 2 --gradient-accumulation-steps 4 \
  --eval-batch-size 2 --early-stopping-patience 3

# end-to-end vs gold-token evaluation
python tests/verify_inference.py   --model-dir ./smartbiz_layoutlmv3_model_cord --n 12
python tests/verify_gold_tokens.py --model-dir ./smartbiz_layoutlmv3_model_cord --n 12
```
