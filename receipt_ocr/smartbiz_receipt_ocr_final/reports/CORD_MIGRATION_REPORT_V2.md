# CORD Migration — Round 2: Publication-Grade Evidence

Companion to `CORD_MIGRATION_REPORT.md` (Round 1), which it extends rather than replaces.
Round 1 established the fix and the retrain; this round supplies the evidence needed to
publish it: a full-split evaluation, an architectural baseline, a measured OCR error rate,
an ablation, and seed variance.

Environment: Windows 11, Python 3.14.1, torch 2.10.0+cu128, transformers 5.3.0,
datasets 4.7.0, NVIDIA RTX 3050 6GB. Every number below comes from a run actually executed;
nothing is extrapolated.

---

## 1. System scope — paper-ready statement

> The system extracts ten receipt fields with a fine-tuned LayoutLMv3 token classifier:
> product name, quantity, unit price, line-item total, subtotal, tax, service charge, grand
> total, cash tendered, and change. All precision, recall, and F1 figures reported in this
> work refer exclusively to these ten learned fields. Two further fields surfaced by the
> system — store name and transaction date — are **not** learned: the CORD ontology contains
> no such categories, so they are recovered by a regular-expression and spatial heuristic
> operating on the top region of the receipt image, and their accuracy has not been measured.
> Any characterisation of overall "receipt understanding accuracy" must therefore be qualified
> as covering the ten learned fields only, and must not be read as evidence for store-name or
> date extraction quality.

---

## 2. Headline results

### 2.1 Entity-level F1 (the learned fields)

| | Round 1 (single seed) | Round 2 (3 seeds) |
|---|---|---|
| Validation F1 | 0.9724 | **0.9788 ± 0.0057** |
| Test F1 | 0.9608 | **0.9686 ± 0.0104** |

Mean ± sample standard deviation over seeds {42, 1337, 2024}, identical configuration.

| Seed | Val F1 | Test F1 | Epochs | Steps |
|---|---|---|---|---|
| 42 *(Round 1, deployed)* | 0.9724 | 0.9608 | 7 | 700 |
| 1337 | 0.9812 | 0.9805 | 15 | 1500 |
| 2024 | 0.9829 | 0.9647 | 11 | 1100 |

**Seed 42 is the worst of the three.** The Round 1 headline of 0.9608 is a pessimistic point
estimate, not a representative one. Papers should quote 0.9686 ± 0.0104.

### 2.2 End-to-end grand-total extraction

Only **95 of the 100** CORD test receipts carry a `total.total_price` annotation — indices
9, 37, 39, 57 and 76 lack it entirely. The brief's assumption that all 100 qualify does not
hold; the denominator is 95.

| Path | Round 1 (n=11) | **Round 2 (n=95)** |
|---|---|---|
| Old 9-label checkpoint + EasyOCR | 1/11 (9.1%) | **14/95 (14.7%)** |
| CORD checkpoint + EasyOCR | 3/11 (27.3%) | **26/95 (27.4%)** |
| CORD checkpoint + gold tokens | 11/11 (100%) | **95/95 (100%)** |

The n=11 estimate held almost exactly at n=95 (27.3% → 27.4%). The gold-token result is
perfect across the entire split: with CORD's reference words and boxes substituted for
EasyOCR and `build_receipt_json` otherwise unchanged, grand-total extraction is exact on all
95 receipts.

Summary-row contamination (a summary line accepted as a product) fell from 5/95 to 3/95. It
is **not** zero and should not be described as eliminated.

---

## 3. Baseline comparison: LiLT vs LayoutLMv3

Identical CORD `DatasetDict`, identical label maps, identical augmentation, class weighting,
metrics, and `TrainingArguments` (20 max epochs, batch 2 × accum 4, LR 3e-5, early stopping
patience 3, seed 42). The only difference is the architecture. Token-id compatibility was
asserted at startup, not assumed: both models use the RoBERTa vocabulary (50 265 = 50 265).

| | LayoutLMv3-base | **LiLT-roberta-en-base** |
|---|---|---|
| Modalities | text + layout + **image** | text + layout only |
| Validation F1 | 0.9724 | **0.9842** |
| Test F1 | 0.9608 | **0.9671** |
| Parameters | 125,933,717 | 130,180,565 |
| Wall-clock training | 29.2 min | **22.3 min** |
| Epochs to early stop | 7 | 11 |

LiLT test per-class:

| Entity | P | R | F1 | Support |
|---|---|---|---|---|
| PRODUCT_NAME | 0.96 | 0.96 | 0.96 | 287 |
| QUANTITY | 0.97 | 0.99 | 0.98 | 237 |
| UNIT_PRICE | 0.95 | 0.93 | 0.94 | 67 |
| ITEM_TOTAL | 0.97 | 0.98 | 0.97 | 272 |
| SUBTOTAL | 0.94 | 0.98 | 0.96 | 66 |
| TAX | 1.00 | 0.98 | 0.99 | 45 |
| SERVICE_CHARGE | 1.00 | 1.00 | 1.00 | 12 |
| GRAND_TOTAL | 0.98 | 0.96 | 0.97 | 96 |
| CASH | 0.94 | 0.94 | 0.94 | 88 |
| CHANGE | 0.95 | 1.00 | 0.97 | 56 |
| **micro avg** | **0.96** | **0.97** | **0.97** | **1226** |

**LiLT outperforms LayoutLMv3 on this task**, in less wall-clock time, despite having no
image branch. The task brief anticipated the opposite. Two qualifications matter before this
is read as a general claim:

1. LayoutLMv3's seed-42 run is the weakest of its three seeds (§2.1). LiLT's 0.9671 sits
   **within** LayoutLMv3's seed spread (0.9686 ± 0.0104), so on the available evidence the
   two architectures are **statistically indistinguishable on test F1**. LiLT was run at one
   seed only, so no variance estimate exists for it.
2. The honest conclusion is narrower than "LiLT is better": on CORD, at this scale, the image
   modality does not measurably contribute. That is consistent with CORD being a
   text-and-layout-dominated task — the fields are identified by position and lexical
   context, not by visual appearance.

---

## 4. OCR error rate and failure attribution

### 4.1 WER / CER

Reference = CORD's gold `valid_line` word sequence; hypothesis = EasyOCR's transcription of
the same image. Metric is the standard Levenshtein formulation, `(S+D+I)/N`, matching `jiwer`
and the Cureus reference paper. Implemented directly (`tests/ocr_error_rate.py`) rather than
adding a dependency, and unit-tested against hand-computed cases in `tests/test_wer.py`
(12/12 pass, with automatic cross-check against `jiwer` when installed).

| Statistic | Value |
|---|---|
| Mean WER | **0.7947** |
| Mean CER | **0.4419** |
| Median WER | 0.8333 |
| WER p25 / p75 | 0.647 / 0.957 |
| WER min / max | 0.136 / 1.632 |
| Receipts measured | 95 |

WER exceeds 1.0 on 19 receipts. This is correct, not a bug: insertions are unbounded, so
`(S+D+I)/N` has no upper limit, and the value is deliberately not clamped.

**Root cause.** `RobustReceiptExtractor` defaults to `easyocr.Reader(["en"])`, but CORD is a
corpus of **Indonesian** receipts. A WER of 0.79 is what running an English-only recogniser on
Indonesian text would produce. This is the single highest-leverage improvement available to
the pipeline and was not attempted in this round.

### 4.2 Does OCR error predict extraction failure?

| Group | n | Mean WER |
|---|---|---|
| Grand total correct | 26 | 0.6593 |
| Grand total wrong | 69 | 0.8457 |

Point-biserial correlation between WER and extraction failure: **r = 0.334, p = 0.00094,
n = 95** — moderate and statistically significant, but far from deterministic.

| WER band | Receipts | Total correct |
|---|---|---|
| < 0.5 | 10 | 7 (70%) |
| ≥ 1.0 | 19 | 3 (16%) |

**Interpretation, stated carefully.** Round 1 claimed "all residual end-to-end error is
attributable to the OCR stage". That is supported by the per-failure attribution below (88.4%
of mismatches), but the correlation shows aggregate transcription quality explains only part
of the variance. The reconciling explanation: what matters is not how many words are misread
overall, but whether *the total token specifically* survives OCR. A receipt can have WER 0.9
and still yield a correct total if the total line happens to be read cleanly. The Round 1
claim should therefore be restated as: *the dominant failure mode is the total token being
misread or missed by OCR*, rather than *overall OCR quality determines accuracy*.

### 4.3 Per-failure attribution

Each mismatch is assigned exactly one cause, checked in order: **OCR** (no EasyOCR token's
digits match the true total), **MODEL** (such a token exists but carries no `GRAND_TOTAL`
label), **PARSE** (token read and labelled, value still wrong). Category counts are asserted
to sum to the mismatch count.

| Cause | Old 9-label checkpoint | CORD checkpoint |
|---|---|---|
| OCR | 61 (75.3%) | **61 (88.4%)** |
| MODEL | 19 (23.5%) | **4 (5.8%)** |
| PARSE | 1 (1.2%) | 4 (5.8%) |
| **Total mismatches** | **81** | **69** |

A clean decomposition: model-attributed failures fell from 19 to 4 while OCR-attributed
failures stayed at exactly 61 in both runs. The retrain fixed what it was supposed to fix and
left the OCR ceiling untouched — which is precisely why the end-to-end number remains at
27.4% despite a token-level F1 of 0.97.

---

## 5. Ablation

Structural template follows Huang et al. (2022) Table 3. Every row differs from the reference
by exactly one factor; identical data, seed 42, and early-stopping criterion throughout.

The label-smoothing row is an **addition, not a removal**: Round 1's `metrics.json` records
`label_smoothing = 0.0`, so the feature — although correctly implemented in Round 1's T-3 fix
— was never exercised. A removal ablation would have duplicated the reference row.

| Configuration | Change | Val F1 | Test F1 | Δ test | Epochs |
|---|---|---|---|---|---|
| **Reference** (CW on, LS 0.0, aug on) | — | 0.9724 | 0.9608 | — | **7** |
| − class weighting | remove | 0.9829 | 0.9780 | +0.0173 | 18 |
| + label smoothing 0.1 | **add** | 0.9826 | 0.9809 | +0.0201 | 13 |
| − augmentation | remove | 0.9851 | 0.9817 | +0.0209 | 17 |
| − class weighting − augmentation | remove | 0.9800 | 0.9756 | +0.0148 | 12 |

### This ablation does not support the shipped configuration

Every variant scored **higher** than the reference. Read naively, that says class weighting and
augmentation both hurt. Three reasons to resist that reading:

1. **Confounded by training length.** The reference terminated at 7 epochs — the earliest of
   all seven runs, which ranged 7 to 18. Its trajectory peaked at epoch 4 (0.9732), dipped,
   and early stopping fired before recovery. Differences in effective training budget plausibly
   dominate the differences in configuration.
2. **Effect sizes sit inside seed noise.** The seed standard deviation on test F1 is 0.0104.
   The four ablation deltas are +1.4σ, +1.7σ, +1.9σ and +2.0σ. With **n = 1 run per cell**,
   none is significant.
3. **The reference seed is the unlucky one.** Against the 3-seed mean of 0.9686, the deltas
   shrink to roughly +0.007 to +0.013 — around one seed-σ.

**Honest conclusion:** this ablation provides *no evidence that class weighting or augmentation
improves* entity F1 on CORD, and weak, non-significant evidence that they may slightly hurt.
Label smoothing at 0.1 likewise shows a positive but non-significant effect. Establishing any
of these properly requires 3–5 seeds per ablation cell (20–35 runs, ~15–25 GPU-hours here),
which was beyond this round's budget. This is reported as an open question, not resolved.

---

## 6. What changed since Round 1

| Task | Gap in Round 1 | What was done | Verification |
|---|---|---|---|
| 1 | End-to-end claim rested on 11 receipts | `--full` flag on both verifiers; whole split evaluated | 95/95 gold, 26/95 EasyOCR; 95/100 qualify, 5 named exclusions |
| 1 | Failures reported only in aggregate | Three-way per-failure attribution (OCR / MODEL / PARSE), decidable from data | Counts asserted to sum to mismatch total |
| 1 | EasyOCR re-run per experiment | Transcriptions cached to `.ocr_cache/` | Reused by Task 3 without re-running OCR |
| 2 | No architectural comparator | LiLT trained on the identical split via `train_lilt.py` | Vocab compatibility asserted (50265 = 50265); 21 labels match |
| 3 | "OCR is the ceiling" was qualitative | WER/CER measured; correlation tested | 12/12 unit tests; r = 0.334, p = 0.00094 |
| 4 | Three design choices shipped untested | Four ablation runs, one factor each | 5-row table; confound and effect sizes reported |
| 5 | Single-seed point estimate | Seeds 1337 and 2024 added | mean ± std over 3 real runs |
| 6 | Scope caveat only in technical prose | Paper-ready paragraph at §1 | — |
| — | Long runs lost to session teardown | `run_experiments.py`: `metrics.json` is the completion marker, completed dirs skipped | Re-invocation is a no-op; survived one teardown |

### Corrections to Round 1's reporting

- **Round 1's 0.9608 test F1 is the worst of three seeds.** Use 0.9686 ± 0.0104.
- **Round 1's claim that all residual error is OCR-attributable is too strong.** Restate as
  §4.2: the dominant failure mode is the total token specifically being lost to OCR.
- **Summary-row contamination is 3/95, not zero.**

---

## 7. Disposition of remaining audit defects

R-7, R-8, R-10, T-6, T-7 and T-8 remain **open and untouched**. This round performed no work
in the code regions they describe:

| ID | Status after Round 2 |
|---|---|
| R-7 | Untouched. No incidental change. |
| R-8 | Untouched. No incidental change. |
| R-10 | Untouched. No incidental change. |
| T-6 | Untouched. No incidental change. |
| T-7 | Untouched. No incidental change. |
| T-8 | Untouched. No incidental change. |

Two items noted in Round 1 also remain open: `database_agent.py:64` still calls
`logging.basicConfig()` at import (the same anti-pattern as R-1, still hijacking backend root
logging), and the English-only EasyOCR configuration described in §4.1.

All six should be re-triaged against current code, since Rounds 1 and 2 have altered behaviour
they may reference.

---

## 8. Artifacts

Checkpoints (none overwritten):
`smartbiz_layoutlmv3_model/` (original 9-label) · `smartbiz_layoutlmv3_model_cord/` (Round 1,
deployed) · `smartbiz_lilt_model_cord/` · four `..._ablation_*/` · two `..._seed*/`

Code: `tests/verify_inference.py`, `tests/verify_gold_tokens.py`, `tests/ocr_error_rate.py`,
`tests/test_wer.py`, `tests/test_parsing.py`, `train_lilt.py`, `run_experiments.py`

Data: `.eval_easyocr_full_cord.json`, `.eval_easyocr_full_old.json`, `.eval_gold_full.json`,
`.ocr_wer_full.json`, `.ocr_cache/`

## 9. Reproduction

```bash
python tests/test_parsing.py                 # 18/18
python tests/test_wer.py                     # 12/12

python tests/verify_gold_tokens.py --model-dir ./smartbiz_layoutlmv3_model_cord --full
python tests/verify_inference.py   --model-dir ./smartbiz_layoutlmv3_model_cord --full \
    --json-out ./.eval_easyocr_full_cord.json
python tests/ocr_error_rate.py --full

python train_lilt.py --output-dir ./smartbiz_lilt_model_cord
python run_experiments.py                    # 6 runs, resumable
python run_experiments.py --summarize        # tables
```
