# CORD Migration — Round 4: OCR failure diagnosis and engine trial

> Rounds 1–3 are recorded in `CORD_MIGRATION_REPORT.md`, `_V2.md`, `_V3.md` and are **not**
> modified here. This file is Round 4 only.
>
> **Shipping reference to beat** (established in Round 3): checkpoint
> `smartbiz_layoutlmv3_model_cord_seed2024`, OCR languages `("en","id")`, mean WER **0.8522**,
> mean CER **0.4846**, end-to-end exact-grand-total **25/95 (26.3%)**, summary-row contamination
> **0/95**. Every candidate below is measured against *both* WER/CER and contamination.

---

## Task 0 — Failure diagnosis (completed before any fix)

### 0.1 What the current pipeline does to an image before OCR

Read directly from `robust_inference.py`, not assumed:

- **`_preprocess_for_ocr(bgr)`** (Bug Fix #4): `BGR→GRAY` → **CLAHE** (`clipLimit=2.0`,
  `tileGridSize=(8,8)`) → **adaptive Gaussian threshold** (`blockSize=15`, `C=11`, `THRESH_BINARY`)
  → **dilation** (`2×2` kernel, 1 iter) → `GRAY→BGR`.
- **`_run_easyocr`** runs EasyOCR **twice** — once on the preprocessed image, once on the original —
  and keeps whichever yields **more detections at ≥ `min_ocr_confidence` (0.2)** (ties → preprocessed).
  So the current design already *cannot* do worse than raw EasyOCR on detection count; it takes the
  better of the two passes. Any Track-A proposal must beat that max, not just beat raw.

There is **no** deskew, no denoising, and no upscaling in the current path. Those are the untouched
levers.

### 0.2 Image resolution is **not** the binding constraint

Across the 100 CORD test images (gold quads live in the same pixel space as the loaded image —
verified against `meta.image_size`):

| | width | height |
|---|---|---|
| min | 228 | 336 |
| median | 864 | 1296 |
| max | 3024 | 4096 |

Median is **1.12 MP**; only **8/100** images have their long side under 800 px. High-resolution
receipts fail too — e.g. test 59 is **3024×4032** and still misread ("Total 680,500" → "880 08")
because the *ink is faint*, not because pixels are missing. **Super-resolution has almost no
headroom here**; the problem is contrast, blur and fading, which upscaling does not fix.

### 0.3 Bucketed failure counts (n = 57 OCR-attributed failures, shipping en,id cache)

Each of the 57 receipts that `verify_inference.py` attributed to the OCR stage was diffed against
CORD's gold `total.total_price` text, restricted to the EasyOCR tokens overlapping the gold total's
bounding box (normalised to 0–1000 to match the cache), not the whole receipt — because Round 2 §4.2
showed aggregate WER only weakly predicts total-extraction failure.

| Bucket | Count | % | Meaning |
|---|---:|---:|---|
| **(a) digit substitution** | **31** | 54% | Total region *was* read, but with wrong glyphs (`0↔O/C`, `3↔J`, `5↔S`, `o↔0`) |
| **(b) detector miss — sparse** | 20 | 35% | EasyOCR returned ≤ 8 words for the *entire* receipt; the total was never detected |
| **(c) merged/split token** | 4 | 7% | Correct digits present but split across tokens (`148.127` → `148` + `127`) |
| **(b) detector miss — localised** | 2 | 4% | Receipt read densely, but no box landed on the total |
| **total** | **57** | | |

So **~54% recogniser errors** (bucket a), **~39% detector errors** (bucket b, 22 receipts), **~7%
tokenisation** (bucket c). There were **zero** pure skew/rotation failures and **no** case where the
total was simply absent from the image.

### 0.4 What the images actually show (8 receipts viewed, across buckets)

Not reasoned about in the abstract — the source images were rendered and inspected:

| Receipt | Res | Gold total | EasyOCR read | Root cause on the actual image |
|---|---|---|---|---|
| test 19 | 576×864 | 176000 | *(0 words)* | **Severely faded** blue thermal; "AMOUNT DUE 176000" barely visible |
| test 30 | 864×1296 | 31,500 | `J1, 500` | **Faded** light-purple thermal, low contrast → `3→J` |
| test 34 | 320×624 | 93.500 | *(2 words)* | **Low resolution** + small line-item font; legible to a human only at zoom |
| test 50 | 864×1296 | 19,500 | *(3 words)* | Repeating **"Darepos" watermark** + **ghosted double-print** overprinting the text |
| test 59 | 3024×4032 | 680,500 | `880 08` | **High-res but faint ink**; threshold adds paper-texture noise |
| test 10 | 576×864 | 17,000 | `17,OC0` | **Soft focus** on otherwise-clean print → `0→O/C` |
| test 43 | 2304×4096 | Rp165000 | `Rp165ooo` | **Clean, legible** print misread `0→o` — pure recogniser weakness |
| test 33 | 576×864 | 148.127 | `148 127` | **Clean, legible**; digits correct but `.` dropped and split into two tokens |

Two distinct populations emerge:

1. **Degradation-limited** (test 19, 30, 34, 50, 59) — faded thermal, watermarks, low resolution.
   Some of this is likely **unrecoverable by any engine** (test 19's ink is barely on the paper).
2. **Recogniser-limited** (test 10, 43, 33) — the print is perfectly legible to a human, EasyOCR's
   recogniser simply substitutes `0↔O/o` or mis-tokenises. **This is directly addressable by a
   better recognition network** and is the same `0↔o` class of error that dominates bucket (a).

### 0.5 Feasibility gate — what can actually run on this box

Round 3's lesson was to not recommend a fix that can't be executed. Checked before recommending:

- **Python 3.14.1**, `torch==2.10.0+cu128` / `torchvision 0.25.0` (fragile pin), EasyOCR 1.7.2.
- **`paddlepaddle` → "No matching distribution found"** for Python 3.14. Native PaddleOCR is **not
  installable** here.
- **Tesseract**: no native binary on PATH, `pytesseract` not importable. Installable via choco but
  literature rates it *below* EasyOCR on receipt digits — low expected value for the cost.
- **`rapidocr-onnxruntime` (1.2.3)** ships PP-OCR's **DBNet detector + PP-OCR CRNN recogniser** as
  ONNX models running on **`onnxruntime` (CPU wheel 1.28.0 exists for 3.14)** — a genuinely
  *different detector and recogniser* from EasyOCR, with **no `paddlepaddle` and no torch
  dependency**, so it cannot disturb the pinned EasyOCR environment. **This is the viable Track-B
  engine.**

### 0.6 Recommendation (as diagnosed) and the direction actually taken

The Task-0 evidence was **mixed but weighted toward the recogniser**: bucket (a) is the largest at
54%, and image inspection showed a real subset (test 10, 33, 43) is legible print EasyOCR simply
misreads — headroom a stronger recogniser could capture. The *diagnosis-driven* first choice was
therefore **Track B**: trial RapidOCR (ONNX PP-OCR), the only alternative engine installable on this
Python 3.14 / pinned-torch box (`paddlepaddle` has no 3.14 wheel; RapidOCR sidesteps it via
`onnxruntime`, isolated from EasyOCR/torch). RapidOCR was installed, smoke-tested, then **removed at
the maintainer's explicit instruction to keep EasyOCR as the sole engine.** Track C (voting) fell
with it, since it required a viable second engine.

**Pivot — Track A within EasyOCR.** With the engine fixed, the levers become (A1) the image
preprocessing that feeds EasyOCR and (A2) EasyOCR's own `readtext` parameters
(`mag_ratio`, `contrast_ths`/`adjust_contrast` for faded thermal, `low_text`/`text_threshold` for
the sparse-detection bucket). This is a strong fit for the Task-0 diagnosis anyway: §0.4 showed the
current **hard binarization** both *recovers* faded text (test 19) and *adds paper-texture noise*
(test 59), and a deep OCR recogniser is trained on natural/grayscale imagery, not binary masks — so
the leading hypothesis became **the Bug-Fix-#4 adaptive threshold is actively hurting EasyOCR.**

**Honest scope caveat carried into Task 1:** a meaningful share of the 57 failures are
degradation-limited (faded ink, watermarks) where the digit is barely present in the source. No
amount of preprocessing recovers ink that is not on the paper, so 0 OCR failures is not reachable on
this corpus. Track A is pursued because Task 0 shows real headroom on the recogniser- and
detector-limited subsets — not on the promise of eliminating the OCR ceiling.

---

## Task 1 — Track A: preprocessing + EasyOCR-parameter ablation

Engine held fixed (EasyOCR 1.7.2, `en,id`, checkpoint `..._seed2024`). Each config is a full
independent EasyOCR pass over the 95 scorable receipts; the OCR cache and eval JSON are **keyed by
the full config** (`ocr_config_slug()` — locale + preprocessing mode + upscale flag + sorted
`readtext` overrides), fixing the Round-3 caching trap for the extra dimensions this round adds. The
shipping default (`binarize`, no upscale, no overrides) collapses to the locale-only slug, so
Round 3's `.ocr_cache_en_id` remains the reusable **REF** without a re-run.

### 1.1 Preprocessing-mode ablation (readtext defaults) — the headline result

| Config | Preprocessing | Exact total | OCR/MODEL/PARSE | mean WER | mean CER | Contam. |
|---|---|---:|---|---:|---:|---:|
| **REF** (shipping) | grayscale→CLAHE→**adaptive-threshold**→dilation | 25/95 (26.3%) | 57 / 7 / 6 | 0.8522 | 0.4846 | 0/95 |
| `none` | original image, no preprocessing | **43/95 (45.3%)** | 34 / 7 / 11 | 0.6869 | 0.3207 | 2/95 |
| `clahe` | grayscale→CLAHE only (no threshold) | 42/95 (44.2%) | 38 / 6 / 9 | **0.6686** | **0.2995** | 2/95 |

**The hard binarization was the single largest defect in the OCR path.** Removing it lifts exact
grand-total accuracy from 25 to 42–43 of 95 (**+17–18 receipts, ~+18 pp**), cuts mean WER by ~20%
relative and mean CER by ~34–38% relative, and cuts OCR-attributed failures from 57 to 34–38
(a 33–40% reduction).
This directly confirms the Task-0 hypothesis: feeding EasyOCR's deep recogniser a binary mask
(Bug Fix #4) destroyed digit accuracy; `english_g2`/`latin_g2` want continuous tone.

As OCR improves, the residual bottleneck shifts *downstream* — PARSE failures rise 6 → 9–11 — which
is the expected signature of a fixed OCR stage, not a regression.

**The contamination tradeoff is real but mild, and partly a measurement artifact.** Contam. moves
0 → 2. Inspecting the flagged receipts: idx 20 ("Cashew nuts chkn") is a **false positive** in the
verify harness — its `_SUMMARY_MARKERS` list contains `"cash"`, a substring of `"cashew"` — and the
grand total is correct (377 859 = 377 859). idx 90 flags "Total Item"/"Total Qty" count-rows with a
correct total (29 500). None is the dangerous *summary-row-inflates-the-total* failure behind the
original 145 455 bug. Moreover, **REF's pristine 0/95 was partly because binarization degraded OCR
so badly that too few line items were produced to contaminate** — once real product names are read,
the naive substring detector fires. Net: the accuracy gain dwarfs a 2-receipt, mostly-spurious
contamination signal.

`none` vs `clahe` is a near-tie (43 vs 42 exact — one receipt, within seed noise); `clahe` has the
better transcription quality (WER/CER) because its contrast normalisation helps the faded-thermal
subset without binarizing.

### 1.2 Second-order levers on the de-binarized base

| Config | Change vs `clahe` | Exact | OCR/MODEL/PARSE | WER | CER | Contam. (real) |
|---|---|---:|---|---:|---:|---:|
| `gray` | grayscale only, no CLAHE | 43/95 | 35 / 9 / 8 | 0.7006 | 0.3229 | 2 (1) |
| `clahe+upscale` | + Lanczos upscale <1000px | 42/95 | 39 / 6 / 8 | 0.6724 | 0.3114 | 3 (2) |
| **`clahe+detect`** | + `low_text=0.3`, `text_threshold=0.6` | **45/95** | 33 / 10 / 7 | **0.6500** | 0.3035 | **1 (0)** |

- **Upscaling does not help** (42/95, no gain; WER slightly worse). Task 0 predicted this: only 8
  images are <1000px, and Lanczos cannot add detail that faded/small capture never recorded.
  Rejected.
- **Sensitive detection helps** — lowering EasyOCR's CRAFT thresholds (`low_text` 0.4→0.3,
  `text_threshold` 0.7→0.6) makes the detector fire on fainter strokes, directly targeting the
  Task-0 sparse-detection bucket (b). It lifts exact accuracy 42→45 and gives the **lowest WER
  (0.6500) and lowest contamination (1/95, of which 0 are real** — the single flag is the
  "cash"⊂"Cashew" harness false positive).

**Honest caveat on the detection increment.** The 42→45 gain came from *fixing 7 receipts while
breaking 4* (net +3), and the two thresholds were selected on the same 95 test receipts. So the
+3 is partly test-selected and should be read as an upper estimate — unlike the de-binarization
win (+17), which is large, diagnosis-predicted and threshold-independent. There is no separate
held-out OCR-scoring split in this project (all 95 scorable receipts are the test set), so this
cannot be validated further here without a new annotation effort; it is flagged rather than hidden.

---

## Task 2 — Full evaluation and comparison

**Cache-keying confirmed before any run.** Every config's OCR cache and eval JSON are keyed by
`ocr_config_slug(languages, preprocess_mode, upscale, readtext_kwargs)` and each cache file is
stamped with its full `ocr_config`; `ocr_error_rate.py` recomputes the same slug and refuses a
locale/label mismatch. The Round-3 default (binarize, en,id) collapses to `.ocr_cache_en_id`, so
the REF row below is Round 3's artifact reused unchanged, not a re-run.

### 2.1 All candidates vs the shipping reference (n=95, seed2024, en,id)

| Config | Exact grand-total | OCR/MODEL/PARSE | mean WER | mean CER | Contam. (real) |
|---|---:|---|---:|---:|---:|
| **REF** — binarize *(shipping, Round 3)* | 25/95 (26.3%) | 57 / 7 / 6 | 0.8522 | 0.4846 | 0/95 (0) |
| none | 43/95 (45.3%) | 34 / 7 / 11 | 0.6869 | 0.3207 | 2/95 (1) |
| clahe | 42/95 (44.2%) | 38 / 6 / 9 | 0.6686 | 0.2995 | 2/95 (1) |
| gray | 43/95 (45.3%) | 35 / 9 / 8 | 0.7006 | 0.3229 | 2/95 (1) |
| clahe+upscale | 42/95 (44.2%) | 39 / 6 / 8 | 0.6724 | 0.3114 | 3/95 (2) |
| **clahe+detect** *(recommended)* | **45/95 (47.4%)** | 33 / 10 / 7 | **0.6500** | 0.3035 | **1/95 (0)** |

"real" contamination excludes the idx-20 "cash"⊂"Cashew" harness false positive.

### 2.2 Is the contamination change a genuine tradeoff?

Partly, and it must be stated as one rather than averaged away — but on inspection it is not a real
regression. Across the de-binarized configs the raw contamination count rises 0→1–3, but:

- The recommended `clahe+detect` has the **lowest** raw count (1) and **zero real** contamination.
- REF's 0/95 is inflated by its own failure: with WER 0.85 it read too few product tokens to
  produce a contaminating line item in the first place. Contamination and accuracy are not
  independent here — the honest comparison is "0/95 on a pipeline that gets 25 totals right" vs
  "0 real /95 on a pipeline that gets 45 right."

So the recommended config is **not** the improve-WER-but-lose-contamination tradeoff the brief warned
about; it improves accuracy, WER, CER **and** real contamination simultaneously. `clahe+upscale`
*is* a mild tradeoff (2 real contam, no accuracy gain) and is rejected on that basis too.

### 2.3 Track C (voting) — not pursued

Track C required a second engine with different error characteristics. The only feasible second
engine here (RapidOCR/ONNX PP-OCR) was removed at the maintainer's instruction to keep EasyOCR as
the sole engine, so there is no second engine to reconcile against and voting is out of scope for
this round.

---

## Task 3 — Verdict, deployment, and defect disposition

### 3.1 Verdict: a genuine improvement

Unlike Round 3 (a refuted hypothesis), Round 4 found a **large, real, diagnosis-driven improvement**.
Removing the Bug-Fix-#4 hard binarization is the load-bearing change; adding sensitive detection is a
smaller, partly test-selected increment on top.

| Metric | REF (shipping) | Recommended (clahe+detect) | Change |
|---|---:|---:|---|
| Exact grand-total | 25/95 (26.3%) | 45/95 (47.4%) | **+20 receipts, +21.1 pp** |
| mean WER | 0.8522 | 0.6500 | −0.2022 (−23.7% rel) |
| mean CER | 0.4846 | 0.3035 | −0.1811 (−37.4% rel) |
| OCR-attributed failures | 57 | 33 | −24 |
| Real summary-row contamination | 0/95 | 0/95 | unchanged |

The conservative subset of this result — "remove binarization" alone (`clahe`, 42/95) — is the part
that is threshold-independent and would survive on a held-out split; the recommendation ships the
full `clahe+detect` but a maintainer wanting zero test-tuning can set `RECEIPT_PREPROCESS_MODE=clahe`
and drop the detection overrides for 42/95 with no test-selected component.

### 3.2 Deployment change (env-overridable for rollback)

| Item | Before (Round 3) | After (Round 4) | Override |
|---|---|---|---|
| Preprocessing | `binarize` (grayscale→CLAHE→adaptive-threshold→dilation) | `clahe` (grayscale→CLAHE, no threshold) | `RECEIPT_PREPROCESS_MODE=binarize` |
| EasyOCR detection | defaults (`low_text=0.4`, `text_threshold=0.7`) | `low_text=0.3`, `text_threshold=0.6` | library `DEFAULT_OCR_READTEXT_KWARGS` |
| Checkpoint | `..._seed2024` | `..._seed2024` *(unchanged)* | `RECEIPT_MODEL_DIR` |
| Locale | `en,id` | `en,id` *(unchanged)* | `RECEIPT_OCR_LANGUAGES` |

Code: `robust_inference.py` gains `DEFAULT_PREPROCESS_MODE` / `DEFAULT_OCR_READTEXT_KWARGS`
constants (with the measured justification inline), a `preprocess_mode` / `upscale_small` /
`ocr_readtext_kwargs` parameter on `RobustReceiptExtractor` (unset → the new defaults; explicit
values honoured verbatim so any ablation cell reproduces), and matching `--preprocess-mode` /
`--upscale-small` / `--ocr-param` CLI flags. `app.py` reads `RECEIPT_PREPROCESS_MODE`.
`_preprocess_for_ocr` now takes `mode` and `upscale`. **All existing `log.info`/`log.debug`
debuggability is retained; new code only adds logging.**

**Exact reproduction commands** (the shipping config, since `verify_inference.py --preprocess-mode`
still defaults to `binarize` to keep prior-round REF reproduction as its no-arg behaviour):

```
python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord_seed2024 \
    --languages en,id --preprocess-mode clahe \
    --ocr-param low_text=0.3 --ocr-param text_threshold=0.6 --full
python tests/ocr_error_rate.py --languages en,id --preprocess-mode clahe \
    --ocr-param low_text=0.3 --ocr-param text_threshold=0.6 --full
```

### 3.3 Disposition of the untouched defects

Round 4 changed only the OCR front-end (preprocessing + EasyOCR parameters) and its evaluation.
Confirmed **not touched**, consistent with their prior-round disposition:

| ID | Item | Status |
|---|---|---|
| R-7 | unused `ah` var in scoring | untouched |
| R-8 | duplicate `normalize_bbox` variants | untouched |
| R-10 | double `_bbox_union` per span | untouched |
| T-6 | class-weight smoothing default drift | untouched (train-only; no training this round) |
| T-7 | eval-time memory of full logits | untouched (train-only) |
| T-8 | dead `kaggle_val_ds=None` init | untouched (train-only) |
| — | `database_agent.py:64` logging issue | untouched — not in this round's diff |

`train_layoutlm.py`, `train_lilt.py` and every Round 1–3 checkpoint, cache and report are unchanged
(no retraining, no overwrites). New artifacts use round-scoped names (`.eval_r4_*`,
`.ocr_cache_en_id__*`, `.ocr_wer_r4_*`).

### 3.4 Where the ceiling now is

With OCR-attributed failures down from 57 to 33, the residual failure mix has shifted: OCR remains
the largest single category at 33 — still close to twice the combined MODEL (10) + PARSE (7) of 17,
not a rival to it, though down from roughly 4× that combined count at REF (57 vs 13). What changed is
that the remaining OCR failures are concentrated in the genuinely degradation-limited receipts from
Task 0 §0.4 (faded-to-invisible thermal like test 19, heavy watermark+ghosting like test 50) that no
preprocessing recovers. The
next-highest-value work is therefore no longer the OCR front-end — it is the MODEL/PARSE layer, or
source-image capture quality, not another EasyOCR knob.

---

## Round 4.1 — Prose-accuracy pass (documentation only)

A dedicated audit of every comparative/magnitude claim across all four reports
(`CORD_MIGRATION_REPORT.md`, `_V2.md`, `_V3.md`, `_V4.md`): each hit's qualitative label was
re-computed against the numbers in its own section, and characterisation language that the arithmetic
did not support was reworded. **No table, figure, or measured number was altered — only wording.**

### Defects found and corrected (3)

**1. `_V3.md` §5 (verdict table) — "unchanged" asserted a false identity.**
- *Before:* "**Refuted.** End-to-end accuracy is unchanged (25–27/95 across all four cells)."
- *After:* "**Refuted.** End-to-end accuracy does not improve — 25–27/95 across all four cells, a 2-receipt spread within noise."
- *Computation:* the four cells are 26, 27, 25, 25 — not identical, so "unchanged" is false; max − min = 2 receipts (2/95 = 2.1 pp), which is the "within noise" claim §2.3 already makes. Reworded to state non-improvement rather than identity.

**2. `_V4.md` §1.1 — "nearly halves" overstated the reduction.**
- *Before:* "…and nearly halves OCR-attributed failures (57 → 34–38)."
- *After:* "…and cuts OCR-attributed failures from 57 to 34–38 (a 33–40% reduction)."
- *Computation:* 57 → 34 is (57−34)/57 = 40.4%; 57 → 38 is 19/57 = 33.3%. Halving is a 50% reduction; the actual reduction is 33–40%, so "nearly halves" overstates it.

**3. `_V4.md` §3.4 — "rival" understated a ~2× gap.**
- *Before:* "…MODEL (10) and PARSE (7) together now rival OCR as the bottleneck…"
- *After:* "…OCR remains the largest single category at 33 — still close to twice the combined MODEL (10) + PARSE (7) of 17, not a rival to it, though down from roughly 4× that combined count at REF (57 vs 13)…"
- *Computation:* MODEL + PARSE = 10 + 7 = 17; OCR = 33; 33/17 = 1.94× — OCR is nearly twice as large, not comparable. For calibration against REF: 57 / (7 + 6) = 57/13 = 4.38×, so the ratio fell from ~4× to ~2×.

### Iterations

Three full scan passes: Iteration 1 found the three defects above; Iterations 2 and 3 were both
clean (zero new defects) — two consecutive clean scans, so the loop terminated at three.

### No data-integrity issues fixed silently; one trivial rounding note flagged

One table cell was noted but **not** altered (out of scope — it is a measured figure, not prose):
`_V2.md` §5 ablation table, "− class weighting" row records **Δ test = +0.0173**, whereas the row's
own displayed values give 0.9780 − 0.9608 = **0.0172** (off by 0.0001, consistent with the stored
F1s carrying more precision than the 4-dp display). It has no downstream effect — 0.0172/0.0104 and
0.0173/0.0104 both round to the 1.7σ quoted in the same section. Flagged here for review rather than
touched.

