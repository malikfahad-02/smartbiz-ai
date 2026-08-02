# CORD Migration — Round 3: OCR Locale and Checkpoint Selection

Companion to `CORD_MIGRATION_REPORT.md` (Round 1) and `CORD_MIGRATION_REPORT_V2.md`
(Round 2), which it extends and does not replace. This round changed OCR configuration,
deployment references and re-evaluation only — **no retraining**.

**Headline: the round's primary hypothesis was refuted.** Adding the Indonesian language pack
made OCR transcription *worse*, not better. The change still ships, on a different and
better-evidenced criterion, and the reasoning is set out in §4 and §5.

Environment: Windows 11, Python 3.14.1, torch 2.10.0+cu128, transformers 5.3.0, easyocr 1.7.2,
NVIDIA RTX 3050 6GB. Every figure below comes from a run actually executed on the full n=95
CORD test subset.

---

## 1. Task 0 — pre-change verification

### What matched the brief's assumptions

**One EasyOCR call site, not several.** `easyocr.Reader(...)` is constructed at exactly one
place: `robust_inference.py:1467`, from `easyocr_languages` defaulting to `["en"]`.
`dataset_prep.py`, `train_layoutlm.py` and `train_lilt.py` never touch EasyOCR — training
consumes CORD's gold tokens. `run_easyocr_for_layoutlm()` accepts a pre-built reader and has no
callers. One fix covered everything.

**`["en","id"]` is a valid combination** — verified by actually constructing a Reader, not by
reading documentation. Both languages are in EasyOCR 1.7.2's `latin_lang_list`
(`lang_char` = 114).

**All Round 2 numbers still match disk**, and directory names are as assumed:

| Directory | Val F1 | Test F1 | Epochs |
|---|---|---|---|
| `smartbiz_layoutlmv3_model_cord` (seed 42) | 0.9724 | 0.9608 | 7 |
| `..._seed1337` | 0.9812 | 0.9805 | 15 |
| `..._seed2024` | **0.9829** | 0.9647 | 11 |

Best by validation among the three seeds = **seed 2024**, as the brief assumed.

**`verify_gold_tokens.py` is EasyOCR-free** — it builds words and boxes from CORD's
`valid_line` annotations and calls the processor directly; EasyOCR appears only in a docstring.
The brief's reasoning for skipping it was correct, and it was not re-run.

**Only one functional checkpoint reference exists** — `app.py:83`. `run_experiments.py:32`
points at seed 42 deliberately, as the ablation *reference*, and was correctly left alone.
All other matches are historical prose in the Round 1–2 reports.

### What did not match — four discrepancies

**(a) The language change swaps the recognition network, not just a character list.** This was
not stated in the brief and materially changes what the experiment tests:

| Config | Recognition model | Characters |
|---|---|---|
| `["en"]` | `english_g2.pth` | 96 |
| `["en","id"]` | `latin_g2.pth` | 351 |

`latin_g2` is a 41-language generalist; `english_g2` is English-specialised. This is why the
result could — and did — go the wrong way.

**(b) The OCR cache would have silently invalidated the entire experiment.**
`verify_inference.py` wrote its cache only `if not ocr_file.exists()`, and
`ocr_error_rate.py` read *exclusively* from that cache. Re-running as specified would have
reused the English-only transcriptions and reported **WER 0.7947 unchanged** — and the
natural conclusion, "the locale fix changed nothing," would have been an artefact.
Fixed by keying the cache directory to the locale (`.ocr_cache_en`, `.ocr_cache_en_id`),
adding `--refresh-ocr-cache`, stamping each cache entry with the languages that produced it,
and making `ocr_error_rate.py` refuse to report a mismatched pairing.

**(c) EasyOCR's first-download progress bar crashes on Windows.** The initial `en+id`
construction raised `UnicodeEncodeError: '█'` — the cp1252 console bug seen in Rounds 1–2,
hit by the download progress bar, **not** a language rejection. Any machine fetching
`latin_g2.pth` for the first time would have hit it. `_build_easyocr_reader()` now widens
stdout's error handling for the duration of construction and retries once.

**(d) Applying "highest validation F1" consistently would select a different checkpoint.**
The ablation run `_ablation_no_aug` has val F1 **0.9851** — above seed 2024's 0.9829 — and test
0.9817. Restricting the candidate pool to the three seeds excludes the actual validation
winner. **Decision: ship seed 2024**, because the ablations were run to measure factor
contributions rather than as deployment candidates, and Round 2 established that this delta
(0.0022) is well inside seed noise (σ = 0.0104 on test). Recorded here rather than dropped.

**Minor gap fixed:** `metrics.json` did not record `seed`, leaving directory names as the only
record of which seed produced which numbers. `train_layoutlm.py` now writes it.

---

## 2. Full 2×2 results

The brief called for two evaluation passes. A third and fourth were added to complete the
factorial design, so the checkpoint change and the locale change can be attributed separately
rather than confounded. All four cells: n=95, same receipts, same exclusions.

| Checkpoint | Locale | Exact grand total | WER | CER | Summary-row contamination | OCR / MODEL / PARSE |
|---|---|---|---|---|---|---|
| seed 42 | en *(Round 2 baseline)* | 26/95 (27.4%) | 0.7947 | 0.4419 | 3/95 | 61 / 4 / 4 |
| seed 42 | en,id | **27/95 (28.4%)** | 0.8522 | 0.4846 | **0/95** | 57 / 3 / 8 |
| seed 2024 | en | 25/95 (26.3%) | 0.7947 | 0.4419 | 3/95 | 61 / 6 / 3 |
| **seed 2024** | **en,id** *(shipping)* | 25/95 (26.3%) | 0.8522 | 0.4846 | **0/95** | 57 / 7 / 6 |

WER/CER depend only on the locale, since OCR runs before the model.

### 2.1 The locale hypothesis is refuted

| Metric | en | en,id | Change |
|---|---|---|---|
| Mean WER | 0.7947 | 0.8522 | **+7.2% relative (worse)** |
| Mean CER | 0.4419 | 0.4846 | **+9.7% relative (worse)** |

Round 2 proposed that running an English-only recogniser on Indonesian receipts was driving the
0.79 WER. **That is not what the data shows.** Adding Indonesian degrades transcription,
because the switch replaces a specialised English model with a generalist multi-language one,
while Indonesian orthography is plain ASCII Latin — the 18 additional accented characters
(`Éàáâäçèéëíñóôöúüıł`) are essentially absent from this corpus. Receipts are digit-dominated,
and `english_g2` reads digits more accurately.

The WER→failure correlation also weakened, from r = 0.334 (p = 0.00094) to
r = 0.281 (p = 0.0057).

### 2.2 What the locale change *did* improve

Summary-row contamination — a summary line such as "Sub Total", "PB1 (10%)" or "Total" being
accepted as a product line item — went from **3/95 to 0/95**, reproduced on *both* checkpoints
independently. Correspondingly, OCR-attributed failures fell 61 → 57 in both.

This is the exact failure mode behind the original 145,455-vs-50,000 total-inflation bug that
motivated this entire migration. It is a correctness property rather than a proxy metric, and
it is the reason `("en","id")` ships despite the worse WER.

### 2.3 Nothing moved end-to-end accuracy

All four cells fall in 25–27 of 95 — a spread of two receipts, or 2.1 percentage points.
Neither the locale change nor the checkpoint change shifts end-to-end grand-total accuracy
outside noise. OCR-attributed failures remain 57–61 of roughly 70 in every cell.

**The OCR ceiling identified in Round 2 stands, and this round did not lift it.** The failure
is not the language pack; it is EasyOCR's accuracy on this corpus generally. Closing that gap
needs a different recogniser, image-quality work, or fine-tuning OCR on receipt data — none of
which is a configuration change.

### 2.4 The validation-selected checkpoint scores slightly worse end-to-end

Seed 2024 (val 0.9829) yields 25/95 where seed 42 (val 0.9724) yields 26–27/95. This is not a
contradiction, and it is not a reason to reverse the selection — see §3. With a 2-receipt
spread against 69–70 failures dominated by OCR, the ordering here is noise.

---

## 3. Checkpoint selection methodology

> Checkpoint selection was performed exclusively on validation F1. Among the three seeds
> trained with the reference configuration, seed 2024 achieved the highest validation F1
> (0.9829 vs 0.9812 and 0.9724) and was therefore deployed; its test F1 is 0.9647, and the
> honest headline figure remains the three-seed mean of 0.9686 ± 0.0104. Selecting instead the
> checkpoint with the best *test* F1 (seed 1337, 0.9805) would constitute test-set
> optimisation: the test set would then have informed a modelling decision, and could no longer
> serve as an unbiased estimate of generalisation. That the validation-selected checkpoint is
> not the test-set winner is expected under this protocol — with a seed standard deviation of
> 0.0104 on test F1, the ordering of seeds is within noise, and a selection rule that reordered
> them using test scores would be fitting that noise.

One inconsistency is recorded for completeness: applied across *all* available checkpoints
rather than the three reference-configuration seeds, the same criterion would select
`_ablation_no_aug` (val 0.9851). It was excluded because the ablation runs exist to measure
factor contributions, not as deployment candidates, and because its 0.0022 validation margin is
inside seed noise. A reviewer may reasonably regard this as a candidate-pool choice that
warrants stating — which is why it is stated.

---

## 4. Deployment changes

Both fixes are picked up automatically by anything importing `app.py`; no manual step is
required.

| Location | Before | After |
|---|---|---|
| `app.py` `_MODEL_DIR` | `./smartbiz_layoutlmv3_model_cord` (seed 42) | `./smartbiz_layoutlmv3_model_cord_seed2024` |
| `app.py` `_OCR_LANGUAGES` | *(did not exist; extractor defaulted to `["en"]`)* | `parse_languages(os.environ.get("RECEIPT_OCR_LANGUAGES"))` → `["en","id"]` |
| `robust_inference.DEFAULT_OCR_LANGUAGES` | *(did not exist)* | `("en", "id")` |
| `RobustReceiptExtractor.__init__` | `easyocr_languages` defaulted to `["en"]` | defaults to `DEFAULT_OCR_LANGUAGES`; stored as `self.easyocr_languages` |

Both are overridable without code edits:

```bash
RECEIPT_MODEL_DIR=./smartbiz_layoutlmv3_model_cord   # roll back the checkpoint
RECEIPT_OCR_LANGUAGES=en                             # roll back the locale
```

The CLI gained `--languages` on `robust_inference.py`, `tests/verify_inference.py` and
`tests/ocr_error_rate.py`.

---

## 5. Honest assessment of this round's value

| Claim | Verdict |
|---|---|
| "English-only OCR was causing the high WER" | **Refuted.** en+id raises WER 7.2% and CER 9.7%. |
| "The locale fix is the highest-leverage remaining improvement" | **Refuted.** End-to-end accuracy does not improve — 25–27/95 across all four cells, a 2-receipt spread within noise. |
| "en+id eliminates summary-row contamination" | **Supported.** 3/95 → 0/95, reproduced on two checkpoints. |
| "The deployed checkpoint was not selected on a valid criterion" | **Confirmed and fixed.** Now selected on validation F1 only. |
| "OCR is the dominant remaining failure mode" | **Still true.** 57–61 of ~70 failures in every cell. |

This round did **not** deliver the accuracy improvement it set out to find. Its substantive
outputs are: a corrected and documented checkpoint-selection protocol; elimination of
summary-row contamination; a cache-invalidation bug that would have produced a false negative;
a Windows crash on first model download; and a refuted hypothesis, which usefully redirects
effort away from OCR language configuration and towards OCR quality itself.

The end-to-end figure for the shipping configuration is **25/95 (26.3%)** — marginally below
Round 2's 26/95, entirely within noise. It should be reported as such, not as an improvement.

---

## 6. What did not change

- No retraining. No checkpoint directory, report or artifact from Rounds 1–2 was overwritten.
- `verify_gold_tokens.py` was not re-run; §1 confirms gold tokens never pass through EasyOCR,
  so the 95/95 result is unaffected by anything in this round.
- The Round 2 English-only OCR cache is preserved as `.ocr_cache_en` so its WER remains
  reproducible.
- R-7, R-8, R-10, T-6, T-7, T-8 from the original audit remain open and untouched.
  `database_agent.py:64` still calls `logging.basicConfig()` at import.

## 7. Reproduction

```bash
python tests/test_parsing.py      # 18/18
python tests/test_wer.py          # 12/12

# shipping configuration
python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord_seed2024 \
    --languages en,id --full --json-out ./.eval_r3_seed2024_enid.json
python tests/ocr_error_rate.py --full --languages en,id \
    --eval-json ./.eval_r3_seed2024_enid.json

# Round 2 baseline, still reproducible
python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord \
    --languages en --full
```
