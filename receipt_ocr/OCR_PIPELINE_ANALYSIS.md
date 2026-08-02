# Document-AI Pipeline — Full Analysis Report
### `robust_inference.py` (inference) + `train_layoutlm.py` (fine-tuning)

> Scope: an exhaustive, line-level analysis of both files — every constant, function, class,
> parameter, algorithm, data contract, and CLI flag — plus a defect/risk register derived from
> reading the actual code.

---

# PART 1 — `robust_inference.py`

**Purpose:** EasyOCR → LayoutLMv3 receipt inference. Takes a receipt image, produces structured
JSON: `store_name`, `date`, `line_items[]`, `grand_total`.
**Size:** 1,392 lines. **Consumed by:** `app.py` (`get_extractor()` / `run_ocr()`) for
`POST /api/upload-receipt`.

## 1.1 Module header, imports, global state

| Item | Detail |
|------|--------|
| `from __future__ import annotations` | Line 1 — **placed before the docstring** (see Defect R-9) |
| Docstring | Lines 3–19: "Bug-fix changelog (v2)" documenting 4 fixes |
| Stdlib imports | `argparse`, `json`, `logging`, `math`, `re`, `pathlib.Path`, `typing` |
| Third-party | `cv2` (OpenCV), `easyocr`, `numpy as np`, `torch`, `PIL.Image/ImageFile`, `transformers.LayoutLMv3ForTokenClassification`, `LayoutLMv3Processor` |
| `ImageFile.LOAD_TRUNCATED_IMAGES = True` | Line 36 — tolerate partially-corrupt JPEGs |
| `logging.basicConfig(level=logging.DEBUG, format="[%(levelname)s] %(message)s")` | Lines 41–44 — **global side effect at import time** (see Defect R-1) |
| `log = logging.getLogger("robust_inference")` | Line 45 |

### The 4 documented bug fixes (the file's design thesis)
1. **Strict float parsing** — `_sanitize_price` no longer glues digit sequences together.
2. **Y-axis cutoff** — spatial clustering rejects tokens far below the product anchor (footer data).
3. **Header extraction** — `store_name`/`date` via heuristics on the top 30% of the image, because
   the 9-label model was never trained on `STORE_NAME`/`DATE`.
4. **OCR preprocessing** — grayscale → CLAHE → adaptive threshold → dilation before EasyOCR.

## 1.2 Entity constants & alias map (lines 51–73)

```
CANONICAL_PRODUCT = "PRODUCT"     CANONICAL_QTY   = "QUANTITY"
CANONICAL_UNIT    = "UNIT_PRICE"  CANONICAL_TOTAL = "ITEM_TOTAL"
```

`ENTITY_ALIASES` — normalises label variants across training generations:

| Raw label(s) | Canonical |
|---|---|
| `PRODUCT`, `PRODUCT_NAME`, `ITEM`, `ITEM_NAME` | `PRODUCT` |
| `QTY`, `QUANTITY` | `QUANTITY` |
| `UNIT_PRICE`, `PRICE`, `UNITPRICE` | `UNIT_PRICE` |
| `TOTAL_PRICE`, `ITEM_TOTAL`, `LINE_TOTAL` | `ITEM_TOTAL` |
| `STORE_NAME`, `DATE`, `GRAND_TOTAL` | pass-through (added by Kaggle CVAT training data) |

This alias layer is why the inference code survives model retraining with a different label schema.

## 1.3 Path resolution

**`_resolve_image_path(image_path) -> Path`** (79–102)
If the path doesn't exist, retries the *filename* against 5 search dirs in order:
`cwd`, `cwd/images`, `cwd/dataset/test/image`, `cwd/dataset/dev/image`, `cwd/dataset/train/image`.
Raises `FileNotFoundError` with a guidance message if all fail.

## 1.4 Bbox utilities

| Function | Lines | Behaviour |
|---|---|---|
| `normalize_bbox(bbox, width, height)` | 108–122 | Scales `[x0,y0,x1,y1]` px → **0–1000** ints, clamps, swaps inverted coords. Returns `[0,0,0,0]` if width/height ≤ 0. **Can produce zero-area boxes.** |
| `_bbox_from_easyocr_polygon(bbox)` | 125–135 | 4-point polygon → axis-aligned `[minx,miny,maxx,maxy]` floats. Defensive: returns zeros for malformed input. |
| `_label_parts(label)` | 138–144 | `"B-PRODUCT"` → `("B","PRODUCT")`; bare `"PRODUCT"` → `("B","PRODUCT")`; empty → `("","O")`. |
| `_canonical_entity(entity)` | 147–149 | Uppercase + strip + `ENTITY_ALIASES` lookup (unknown passes through). |
| `_bbox_center(box)` | 152–153 | `(cx, cy)` midpoint. |
| `_bbox_union(boxes)` | 156–161 | Min/max envelope of a box list. |
| `_euclidean(a, b)` | 164–165 | `math.hypot` distance. |

## 1.5 Numeric parsing — the core of Bug Fix #1

**`_strict_parse_float(text) -> Optional[float]`** (171–239) — the single most important function.

Pipeline:
1. Strip currency glyphs `@ $ € ¥ £ ₹` and word-boundary `USD|IDR|RP|Rp` (case-insensitive).
2. **Thousand/decimal separator disambiguation:**
   - Both `,` and `.` present → whichever appears **last** is the decimal separator
     (`1.500,00` → European; `1,500.00` → US).
   - Only `,` → 2 parts with a 1–2 digit tail = decimal (`38,50`); otherwise thousands (`11,000`).
   - Only `.` → if every part after the first is exactly 3 digits, treat as Indonesian thousands
     (`20.000` → `20000`); >2 dots with irregular grouping → strip all; else decimal point.
3. **Hard validation:** must fully match `-?\d+(?:\.\d+)?`, else **reject (`None`)** — this is the
   anti-concatenation guard.
4. **Sanity ceiling:** value > `1e9` rejected as a concatenation artifact (logged as WARNING).

**`_sanitize_qty(text)`** (242–260) — uppercases, strips `PCS|PC|QTY|EACH|EA`, removes `X`, takes
the first `\d+(\.\d+)?` match; returns `int` when integral, else `float`.

**`_sanitize_price(text)`** (263–269) — thin delegate to `_strict_parse_float`. **Currently dead
code** (no caller in this file) — retained for API compatibility.

## 1.6 Header/heuristic constants

- **`_DATE_PATTERNS`** (276–301) — 6 compiled regexes:
  1. `dd/mm/yyyy` (also `-` `.` separators) 2. `yyyy/mm/dd`
  3. `10 Jan 2025` 4. `Jan 10, 2025` 5. `August 9th, 2025` (ordinals) 6. `9th August 2025`
- **`_SKIP_WORDS`** (304–309) — 27 footer/keyword tokens that disqualify a line from being a store
  name (`total`, `cash`, `change`, `tax`, `npwp`, `telp`, `terima`, `kasih`, `www`, `http`, …).
- **`_PRICE_PATTERN`** (315–320) — matches a standalone price token: optional `$`, then either a
  grouped-thousands form (`16,000`, `1.500.000`, `16,000.50`) or a simple form (`16.50`, `16000`).
- **`_SKIP_ROW_WORDS`** (323–327) — 16 words marking a row as non-product (`subtotal`, `tax`, `tip`,
  `cash`, `change`, `credit`, `card`, `discount`, `balance`, `service`, `gratuity`, `void`,
  `refund`, `receipt`, …).
- **`_TOTAL_KEYWORDS`** (330) — `total`, `amount due`, `total due`, `grand total`.
- **`MAX_Y_DISTANCE_FROM_ANCHOR = 80`** (710) — ±8% of normalised height; the Bug Fix #2 constant.

## 1.7 Row grouping & spatial fallback

**`_group_words_into_rows(words, boxes, y_tolerance=28)`** (333–355)
Sorts by Y-center, then greedily accumulates into a row while `|y - running_mean_y| ≤ 28`;
each completed row is sorted left→right by `x0`. Uses a **running mean** of the row's Y so rows
drift with slightly skewed scans.

**`_extract_line_items_spatial(words, boxes)`** (358–414) — label-free fallback for the common
right-aligned-price layout. Per row:
1. Find tokens matching `_PRICE_PATTERN`; skip row if none.
2. Take the **rightmost** price as the line total; parse via `_strict_parse_float`; skip if ≤ 0.
3. Product name = words whose `x1 < price_left_x + 50` and that aren't prices.
4. Reject rows whose name intersects `_SKIP_ROW_WORDS`, or that are purely numeric/time-like
   (`[\d\s:.,\-/()xX%_]+`).
5. Emit `{product_name, quantity: 1, unit_price: price, item_total: price}`.

**`_extract_grand_total_heuristic(words, boxes)`** (417–435) — scans rows **bottom-up**, skips rows
containing `subtotal|sub_total|tax|tip|credit`, and on the first row containing a `_TOTAL_KEYWORDS`
term returns the rightmost parseable positive number.

## 1.8 Header extraction (Bug Fix #3)

**`_extract_header_heuristic(words, boxes) -> (store_name, date)`** (438–556)

- **Region:** only words with Y-center ≤ `TOP_CUTOFF = 300` (top 30% of 0–1000 space).
- **Date:** try each `_DATE_PATTERNS` regex against each individual word; if none match, retry
  against **all top words joined** (catches dates split across OCR tokens).
- **Store name:** re-groups top words into lines (new line when Y jumps > 30), inspects the first
  4 lines, and **skips** a line if it: matches a date pattern, is purely numeric
  (`[\d\s,.\-/]+`), contains a time (`HH:MM`) or `AM/PM`, intersects `_SKIP_WORDS`, or is < 2 chars.
  Accepts up to **2** surviving lines, joined with a space.

**`_extract_store_or_date(words, labels, entity_name)`** (559–586) — legacy model-label-based span
extractor (B starts a new chunk, I continues). Documented as always returning `""` for the 9-label
model; kept for post-retraining compatibility.

## 1.9 Span building

**`_build_product_spans(tokens)`** (592–644) — groups `PRODUCT` tokens into multi-word anchors.
Sorted by (cy, cx). A new span starts on prefix `B`; an `I` token **continues** the span only if
`dy ≤ max(55, prev_height × 1.8)` **and** horizontal gap `dx ≤ 240`. Each span returns
`{tokens, bbox (union), center}`.

**`_merge_value_spans(token_list)`** (650–669) — joins consecutive B+I tokens into text spans
(`B-QUANTITY "8"` + `I-QUANTITY "PCS"` → `"8 PCS"`).

**`_extract_prices_from_tokens(token_list)`** (675–701) — Bug Fix #1 continued. **Strategy 1:** parse
each token individually. **Strategy 2 (only if 1 yielded nothing):** parse merged B+I spans
(recovers `"@20" + ".000"` → `20000`). This ordering is what prevents `11000 + 11000 → 1100011000`.

## 1.10 Spatial clustering — `cluster_receipt_items(words, boxes, labels)` (713–954)

The heart of the file. Returns a list of line-item dicts.

**Step 1 — Tokenise.** Guard: the three input lists must be equal length, else `[]`. Builds token
records `{idx, word, box, center, prefix, entity}` (skips malformed boxes).

**Step 2 — Anchors.** `_build_product_spans` → product anchors. If none, returns `[]` (triggering
the spatial fallback upstream).

**Step 3 — Candidate values.** All tokens whose entity ∈ {QUANTITY, UNIT_PRICE, ITEM_TOTAL}.

**Step 4 — Assignment.** For each value token, score every anchor:
- **Y gate (Bug Fix #2):** reject if `vt_cy − a_cy > 80` (below → footer) or `< −80` (too far above).
- **X window:** `left = ax0 − max(40, 0.25·aw)`, `right = ax1 + max(220, 2.8·aw)` — deliberately
  wide on the right for right-aligned prices. Reject if `vt_cx` outside.
- **Score:** `euclidean(anchor_center, token_center) / radius`, where
  `radius = hypot(right−left, 2·80)`; **+0.15 penalty** if the token sits left of the product name.
- Winner must satisfy `best_score ≤ 1.0`, else the token is logged as **ORPHANED**.

**Step 5 — Build line items.** Per cluster:
- **Quantity:** `_sanitize_qty` over merged QTY spans; first value wins, default `1`.
- **Prices:** `_extract_prices_from_tokens` on UNIT and TOTAL buckets separately.
- **Smart reassignment:** union of all positive prices, deduplicated + sorted.
  - **≥2 prices:** if `unit_price` is missing, `item_total` is missing, **or** `unit > total`,
    reassign `unit = min`, `total = max`.
  - **1 price:** fill whichever of the two is missing; if both missing → assign to `item_total`
    (documented as the safer default).
- **Derivation:** `item_total = unit × qty` if total missing; `unit = total / qty` if unit missing
  (guarded against `ZeroDivisionError`).
- Emits `{product_name, quantity, unit_price, item_total, cluster_anchor_index}` — quantity is
  down-cast to `int` when it is an integral float.

Extensive `log.info` / `log.debug` at every decision point (anchors, assignment, rejection reason,
orphans, final values) — this file is built to be *debuggable*.

## 1.11 `build_receipt_json(words, boxes, labels)` (960–1048)

Assembly + precedence logic:

1. `cluster_receipt_items(...)`; **if empty → `_extract_line_items_spatial(...)`**.
2. `store_name, date = _extract_header_heuristic(...)`.
3. If heuristic gave nothing → try `_extract_store_or_date` (model labels). For **date**, the model
   value is accepted **only if it matches a `_DATE_PATTERNS` regex** — an explicit guard against the
   model mislabelling `TOTAL`/`CASH` as `DATE`.
4. `grand_total = round(sum(item_total), 2)`; **if 0.0** → `_extract_grand_total_heuristic`.
5. Strip the internal `cluster_anchor_index` key from every item.
6. **Model-label overrides (highest precedence, applied last):**
   - `GRAND_TOTAL` tokens → joined + `_strict_parse_float`; if parseable, **overrides** the sum.
   - `STORE_NAME` tokens → accepted only if ≤ 6 tokens, ≤ 60 chars, and no price-like content
     (`\$|\d{1,3}[.,]\d{2}`).
   - `DATE` tokens → accepted only if ≤ 8 tokens and matches a date regex.

**Return schema (6 keys):**
```json
{ "store_name": str, "date": str, "line_items": [...], "grand_total": float,
  "vendor": str,      // duplicate of store_name (post-Kaggle key)
  "total":  str }     // stringified grand_total (post-Kaggle key)
```

## 1.12 Standalone reusable helpers

**`normalize_bbox_layoutlm(bbox_4pt, image_width, image_height)`** (1055–1095) — 4-point polygon →
`[left, top, right, bottom]` 0–1000, **guaranteeing `left < right` and `top < bottom`** (returns
`[0,0,1,1]` on degenerate input). Stricter than `normalize_bbox` (§1.4).

**`run_easyocr_for_layoutlm(image_path, reader, min_confidence=0.3)`** (1098–1160) — runs a
**pre-initialised** `easyocr.Reader` (the docstring explicitly warns never to construct a Reader
per-call: 10–30 s load would destroy DataLoader throughput). Drops sub-threshold detections,
**splits multi-word detections into individual words sharing the same box**, and returns
`{words, boxes, image_width, image_height, raw_results}` or `None` on failure.

## 1.13 OCR preprocessing (Bug Fix #4)

**`_preprocess_for_ocr(bgr_image)`** (1166–1205) — 4 stages:
1. `cvtColor BGR→GRAY`
2. **CLAHE** — `clipLimit=2.0`, `tileGridSize=(8,8)` (local contrast normalisation)
3. **Adaptive threshold** — `ADAPTIVE_THRESH_GAUSSIAN_C`, `THRESH_BINARY`, `blockSize=15`, `C=11`
4. **Dilation** — `np.ones((2,2))` kernel, 1 iteration (thickens thin thermal-printer strokes)
Converts back `GRAY→BGR` because EasyOCR expects 3 channels.

## 1.14 `class RobustReceiptExtractor`

**`__init__(model_dir="./smartbiz_layoutlmv3_model", easyocr_languages=None → ["en"], min_ocr_confidence=0.2)`** (1212–1235)
- Device: `cuda` if available else `cpu`.
- `LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)` — **apply_ocr=False is critical**:
  EasyOCR supplies the words/boxes, not the processor's built-in Tesseract.
- `LayoutLMv3ForTokenClassification.from_pretrained(model_dir)` → `.to(device)` → `.eval()`.
- `easyocr.Reader(langs, gpu=cuda_available)`.
- Builds `self.id2label` from `model.config.id2label` (int-keyed).

**`_open_image(path)`** (1237–1239) — context-managed open → `convert("RGB")`.

**`_run_easyocr(image_path)`** (1241–1296) — **runs EasyOCR twice**: once on the preprocessed image,
once on the original, then keeps whichever produced **more detections at or above
`min_ocr_confidence`** (ties → preprocessed). Filters by confidence, strips blanks, returns
`(words, absolute_boxes)`.

**`_predict_word_labels(image, words, boxes)`** (1298–1333) — processor encode
(`truncation=True, padding="max_length", max_length=512, return_tensors="pt"`) → `torch.no_grad()`
forward → `argmax(-1)`. Maps subword predictions back to words via `encoding.word_ids()`, taking
**only the first subword** of each word; everything else defaults to `"O"`. Logs all non-`O`
predictions.

**`extract(image_path)`** (1335–1356) — orchestration: resolve path → open image → EasyOCR →
**early-return an empty result if no words** → `normalize_bbox` on every box → predict labels →
`build_receipt_json`.

## 1.15 CLI (`main()`, 1362–1391)

| Flag | Default | Purpose |
|---|---|---|
| `--image` | **required** | Receipt image path |
| `--model-dir` | `./smartbiz_layoutlmv3_model` | Fine-tuned model dir |
| `--min-ocr-confidence` | `0.2` | EasyOCR confidence floor |
| `--quiet` | off | Raise logger to INFO (suppress DEBUG) |

Catches `FileNotFoundError` → prints error → `SystemExit(2)`; otherwise pretty-prints the JSON.

---

# PART 2 — `train_layoutlm.py`

**Purpose:** production-grade LayoutLMv3 fine-tuning for receipt NER.
**Size:** 741 lines. **Declared upgrades:** GPU+fp16, on-the-fly augmentation,
cosine-with-restarts + early stopping, class-weighted loss, per-class F1.

## 2.1 Imports & data contract

Stdlib: `argparse`, `json`, `random`, `sys`, `collections.Counter`, `pathlib.Path`, `typing`.
ML: `numpy`, `torch`, `torch.nn`, `transformers` (`DataCollatorForTokenClassification`,
`EarlyStoppingCallback`, `EvalPrediction`, `LayoutLMv3ForTokenClassification`, `Trainer`,
`TrainingArguments`), `datasets` (`concatenate_datasets`, `Dataset`, `DatasetDict`).

From **`dataset_prep`**: `build_dataset_dict`, `build_kaggle_dataset`, `build_label_maps`,
`load_split`, `prepare_for_layoutlm` *(imported but never used — Defect T-1)*.

**Data contract** (verified in `dataset_prep.py`): every example is
`{ "image_path": str, "tokens": List[str], "bboxes": List[[x0,y0,x1,y1]] (0–1000), "ner_tags": List[str] }`.
`build_label_maps` scans all splits' `ner_tags` → `(label2id, id2label)`.

## 2.2 `_enforce_accelerator() -> str` (47–71)

Three-way detection with loud banner output:
- **CUDA** → prints device name, VRAM (GB), CUDA version → `"cuda"`.
- **MPS** (Apple Metal) → warns fp16 will be disabled → `"mps"`.
- **Neither** → warns "10+ hours", instructs `--allow-cpu` → `"cpu"`.
`main()` then **aborts with `sys.exit(1)`** on CPU unless `--allow-cpu` is passed.

## 2.3 Data augmentation

**Constants (78–80):**
- `_NOISE_CHARS = list("@#$XxO0Il1")` — glyphs EasyOCR commonly confuses.
- `_NOISE_PREFIXES = ["@","$","","",""]` — 3/5 weighted to *no* prefix.
- `_NOISE_SUFFIXES = ["X","x","PCS","","","",""]` — 4/7 weighted to *no* suffix.

**`augment_tokens_and_boxes(tokens, bboxes, bbox_jitter=5, text_noise_prob=0.05, rng=None)`** (83–145)
- **Bbox jitter:** each of the 4 coords shifted by `randint(−jitter, +jitter)`, clamped to 0–1000,
  with x/y re-ordered if inverted.
- **Text noise** (per token, probability `text_noise_prob`), one of 4 equally-likely types:
  `0` prepend a noise prefix · `1` append a noise suffix · `2` replace a random char with a noise
  char · `3` duplicate a random char ("OCR stutter").
- Returns `(aug_tokens, aug_boxes)`.

## 2.4 `prepare_for_layoutlm_with_augmentation(...)` (151–252)

Params: `dataset_dict`, `label2id`, `processor_name="microsoft/layoutlmv3-base"`,
`max_length=512`, `map_batch_size=1`, `bbox_jitter=5`, `text_noise_prob=0.05`, `augment_train=True`.

- Loads `LayoutLMv3Processor(apply_ocr=False)`; sets `LOAD_TRUNCATED_IMAGES = True`.
- `make_encode_fn(apply_augmentation)` factory — seeds `random.Random(42)` **only** when augmenting
  (reproducibility).
- `encode_batch`: opens images → optionally augments → processor encode
  (`truncation`, `padding="max_length"`, `max_length`) → builds label ids.
- **Label alignment:** `word_ids()`; `None` → `-100`; first subword of a word → `label2id[tag]`
  (missing tag → `label2id["O"]`); subsequent subwords → `-100`. This is the standard HF
  token-classification masking scheme.
- **Augmentation is applied to the `train` split only**; validation/test stay clean for fair eval.
- Returns `(DatasetDict, processor)`.

## 2.5 `class WeightedLossTrainer(Trainer)` (258–286)

- `__init__(class_weights: Optional[Tensor], **kwargs)` — stores weights, delegates to `Trainer`.
- `compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs)`:
  pops `labels`, forwards the model, then applies
  `nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)` (or unweighted if none), flattening
  `logits.view(-1, num_labels)` against `labels.view(-1)`. Falls back to `outputs.loss` when labels
  are absent. The `num_items_in_batch` kwarg keeps it compatible with newer `transformers`.

**Rationale:** receipt NER is dominated by `O` tokens; unweighted CE lets the model score well while
ignoring rare tags like `B-UNIT_PRICE`.

## 2.6 `compute_class_weights(dataset, label2id, smoothing=0.1)` (292–330)

- Counts every non-`-100` label id across `dataset["labels"]`.
- **Smoothed inverse frequency:** `weight_c = (total / (n_classes × count_c)) ** smoothing`.
  Missing classes use `count = 1`. `smoothing=0` → all ones; `1.0` → full inverse frequency;
  the CLI default is **0.15** (mild balancing).
- **Normalises so mean weight = 1.0** (keeps the loss scale stable).
- Prints a per-label table: `count`, `percentage`, `weight`.

## 2.7 `build_compute_metrics(id2label)` (336–383)

- Imports `seqeval.metrics` lazily via `importlib` (accuracy/f1/precision/recall/classification_report).
- Builds `label_list` ordered by label id.
- Inner `compute_metrics(EvalPrediction)`: `argmax(logits, -1)`, drops all `-100` positions, converts
  ids → tag strings, keeps only non-empty sequences.
- Prints the **per-class `classification_report`** each eval (wrapped in try/except so a report
  failure never breaks training).
- Returns `{precision, recall, f1, accuracy}` — **entity-level (seqeval) metrics**, not token
  accuracy.

## 2.8 `main()` — CLI surface (389–458)

**Data paths:** `--train-image-dir`, `--train-json-dir`, `--dev-image-dir`, `--dev-json-dir`,
`--test-image-dir`, `--test-json-dir` (all default `None`).

**Model:** `--base-model` (`microsoft/layoutlmv3-base`), `--output-dir`
(`./smartbiz_layoutlmv3_model`), `--max-length` (512), `--map-batch-size` (1).

**Hyperparameters:** `--epochs` (20), `--train-batch-size` (2), `--eval-batch-size` (2),
`--learning-rate` (3e-5), `--weight-decay` (0.05), `--warmup-ratio` (0.1), `--label-smoothing` (0.0),
`--early-stopping-patience` (3), `--seed` (42).

**Augmentation:** `--bbox-jitter` (5), `--text-noise-prob` (0.05), `--no-augmentation`.

**Class weighting:** `--no-class-weights`, `--class-weight-smoothing` (0.15).

**Hardware:** `--allow-cpu`, `--no-fp16`, `--gradient-accumulation-steps` (4).

**Kaggle:** `--kaggle-base`, `--kaggle-val-ratio` (0.2), `--kaggle-test-ratio` (0.15).

## 2.9 `main()` — execution flow

**[0] Accelerator** → abort on CPU unless `--allow-cpu`; `use_fp16 = (cuda and not --no-fp16)`.

**[1/5] Dataset loading** — three modes:
- **Original mode:** all 6 dirs provided → `build_dataset_dict(...)`.
- **Kaggle-only mode:** `--kaggle-base` present → empty train/val `Dataset.from_list([])`;
  test loaded from dirs if given.
- **Neither** → error + `sys.exit(1)`.

**Kaggle CVAT merge** (when `--kaggle-base`):
1. `build_kaggle_dataset(base)`; warn + skip if empty.
2. **Test split first:** ratio clamped to `[0, 0.4]`; applied only if ratio > 0 and ≥ 3 samples.
3. **Then train/val:** ratio clamped to `[0, 0.5]`, seeded + shuffled.
4. `concatenate_datasets` merges Kaggle train/val/test into the corresponding existing splits.
5. Prints original/Kaggle/combined sample counts.

**Labels:** `build_label_maps(dataset_dict)` → prints count + sorted label names.

**[2/5] Encoding** with augmentation on train only.

**[3/5] Class weights** (unless `--no-class-weights`).

**[4/5] Model:** `LayoutLMv3ForTokenClassification.from_pretrained(base_model, num_labels,
id2label, label2id, ignore_mismatched_sizes=True)` — the last flag allows re-heading the
classifier when the label count differs from the checkpoint.
Collator: `DataCollatorForTokenClassification(tokenizer, padding=True)`.

**`TrainingArguments`** (609–647):

| Setting | Value | Note |
|---|---|---|
| `eval_strategy` / `save_strategy` | `"epoch"` / `"epoch"` | must match for early stopping |
| `load_best_model_at_end` | `True` | |
| `metric_for_best_model` / `greater_is_better` | `"f1"` / `True` | |
| `save_total_limit` | `3` | disk cap |
| `lr_scheduler_type` | `"cosine_with_restarts"` | periodic LR resets to escape sharp minima |
| `fp16` | `use_fp16` | CUDA only |
| `dataloader_pin_memory` | `cuda only` | |
| `dataloader_num_workers` | `0` | **deliberate** — Windows + CUDA + PIL/EasyOCR forking deadlocks |
| `logging_steps` / `logging_first_step` | `20` / `True` | |
| `report_to` | `"none"` | no W&B/TensorBoard |

**[5/5] Training:** `WeightedLossTrainer` + `EarlyStoppingCallback(patience)` → `trainer.train()`.

**Final evaluation:**
- Validation metrics printed (F1 / Precision / Recall).
- Test metrics if the test split is non-empty.
- **Generalization gap** = `val_F1 − test_F1`, with verdicts: `> 0.03` ⚠️ possible overfitting;
  `< 0.01` ✅ excellent; otherwise ✅ acceptable (1–3%).

**Artifacts written to `--output-dir`:**
`model` (via `trainer.save_model`), `processor`, `label2id.json`, `id2label.json`, and
`metrics.json` containing `{validation, test, config{epochs_trained, learning_rate, weight_decay,
bbox_jitter, text_noise_prob, augmentation, class_weights, fp16, effective_batch_size,
lr_scheduler, early_stopping_patience}}`.

---

# PART 3 — Defect & Risk Register

Findings derived from reading the code. Severity: **H**igh / **M**edium / **L**ow.

## 3.1 `robust_inference.py`

| ID | Sev | Finding |
|----|-----|---------|
| **R-1** | **H** | **Global logging hijack.** `logging.basicConfig(level=DEBUG)` executes at *import* time (line 41). Since `app.py` imports this module, the entire FastAPI backend is forced to DEBUG-level root logging, flooding production logs. Should be configured only under `if __name__ == "__main__"`. |
| **R-2** | **H** | **EasyOCR runs twice per image** (`_run_easyocr`, lines 1252–1253): once on preprocessed, once on original. This roughly **doubles OCR latency** on the API's hot path for a heuristic that only picks the higher detection count. |
| **R-3** | **M** | **Inconsistent return schema.** `extract()`'s no-words early return (1347–1352) yields only 4 keys, while `build_receipt_json` returns 6 (`vendor`, `total` missing). Consumers reading `result["vendor"]` will `KeyError` on blank images. |
| **R-4** | **M** | **Separator corruption in two fallbacks.** `_extract_line_items_spatial` (382) and `_extract_grand_total_heuristic` (430) call `.replace(",", ".")` *before* `_strict_parse_float`. For `1,500.50` this produces `1.500.50` → the ">2 dots, irregular grouping" branch strips all dots → **`150050`** instead of `1500.50`. Pass the raw token instead — `_strict_parse_float` already handles separators correctly. |
| **R-5** | **M** | **Silent truncation.** `_predict_word_labels` uses `max_length=512` with `truncation=True`; every word beyond the 512-subword window silently keeps label `"O"`. Long receipts lose their tail with no warning. |
| **R-6** | **L** | **Dead code.** `_sanitize_price` (263) has no caller in the file. |
| **R-7** | **L** | **Unused variable.** `ah = max(1, ay1 - ay0)` (789) is computed but never used in the scoring. |
| **R-8** | **L** | **Duplicate normalisers.** `normalize_bbox` (108) can emit zero-area boxes; `normalize_bbox_layoutlm` (1055) guarantees `left<right`/`top<bottom`. Two behaviours for one concept — inference uses the weaker one. |
| **R-9** | **L** | **Docstring is not `__doc__`.** `from __future__ import annotations` precedes the string literal, so lines 3–19 are a no-op expression; `robust_inference.__doc__` is `None` (affects tooling/help). Same in `train_layoutlm.py`. |
| **R-10** | **L** | Minor inefficiency: `_bbox_union(boxes)` is called twice per span in `_build_product_spans` (once for `bbox`, once inside `_bbox_center`). |

## 3.2 `train_layoutlm.py`

| ID | Sev | Finding |
|----|-----|---------|
| **T-1** | **L** | **Unused import:** `prepare_for_layoutlm` (line 40) is imported but never called — the augmented variant supersedes it. |
| **T-2** | **H** | **"On-the-fly" augmentation is actually baked once.** Augmentation runs inside `Dataset.map()`, which materialises and caches results. Every epoch therefore trains on the *same* augmented copy — not fresh noise per epoch as the docstrings claim ("applied on-the-fly during training"). True per-epoch augmentation requires `set_transform`/`with_transform` or a custom collator. This materially weakens the regularisation benefit. |
| **T-3** | **M** | **`label_smoothing_factor` is a silent no-op.** `TrainingArguments(label_smoothing_factor=...)` is applied by `Trainer`'s internal label smoother *inside its own* `compute_loss`. Because `WeightedLossTrainer.compute_loss` is fully overridden and constructs its own `CrossEntropyLoss`, the flag has **no effect**. `--label-smoothing` silently does nothing. |
| **T-4** | **M** | **Empty-dataset concatenation risk.** In Kaggle-only mode, `Dataset.from_list([])` has no schema; `concatenate_datasets([empty, kaggle_train])` can raise or produce a featureless dataset on some `datasets` versions. Guard with a length check before concatenating (the val/test merges already do this — the **train** merge at line 528 does not). |
| **T-5** | **L** | **Mislabelled metric.** `metrics.json` records `"epochs_trained": trainer.state.global_step` — `global_step` counts **optimizer steps**, not epochs. Should be `trainer.state.epoch`. |
| **T-6** | **L** | **Default drift.** `compute_class_weights(smoothing=0.1)` signature default vs `--class-weight-smoothing` CLI default `0.15`. Harmless (CLI always passes) but confusing. |
| **T-7** | **L** | **Memory:** `compute_class_weights` materialises `dataset["labels"]` (all sequences) in RAM, and `compute_metrics` receives full logits for the eval set (`batch × 512 × n_labels` floats). Fine at current scale, a risk as data grows. |
| **T-8** | **L** | `kaggle_val_ds` is initialised to `None` (498) but only ever assigned/printed inside the non-empty branch — dead initialisation. |

## 3.3 Cross-file observations

- **Label-schema coupling:** inference tolerates schema drift via `ENTITY_ALIASES`, and training
  writes `label2id.json`/`id2label.json` next to the model — inference reads labels from
  `model.config.id2label`, so the two stay consistent automatically.
- **Coordinate contract:** both sides use LayoutLMv3's **0–1000 normalised** box space; training
  jitters within it (`bbox_jitter` clamped 0–1000), inference normalises into it.
- **`apply_ocr=False` on both sides** — the processor never runs its own OCR; EasyOCR is the single
  source of words/boxes in training *and* inference. Good consistency.
- **The heuristic layer is load-bearing.** Because the shipped 9-label model lacks `STORE_NAME`/
  `DATE`, `store_name`/`date` come from regex+spatial heuristics, and `line_items` fall back to
  `_extract_line_items_spatial` whenever the model emits no `PRODUCT` spans. In practice a
  meaningful share of output may be heuristic rather than model-derived — worth stating explicitly
  in any accuracy claim.
- **FYP doc alignment:** the FYP document's "5-stage pipeline" description matches this code
  (preprocess → EasyOCR → LayoutLMv3 → cluster → parse), plus the documented header heuristics
  (stage 6). The doc's claim that the model classifies `PRODUCT/QUANTITY/UNIT_PRICE/ITEM_TOTAL` is
  accurate; `STORE_NAME`/`DATE`/`GRAND_TOTAL` exist as aliases and are only usable after Kaggle
  retraining.

## 3.4 Recommended fix order

1. **R-1** — move `basicConfig` under `__main__` (one-line change, stops production log flooding).
2. **T-2** — switch to `with_transform` if per-epoch augmentation is actually wanted (or correct the
   docstrings/report to say "augmented once at preprocessing time").
3. **R-2** — make the dual OCR pass opt-in (`--dual-ocr`) to halve API latency.
4. **R-4** — drop the pre-`replace(",", ".")` in both fallbacks.
5. **R-3** — return the full 6-key schema from the empty-words path.
6. **T-3 / T-5 / T-1** — remove or wire up `label_smoothing`, fix `epochs_trained`, drop dead import.
