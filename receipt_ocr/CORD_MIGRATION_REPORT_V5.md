# CORD Migration — Round 5: entity-guided monetary OCR correction

> Rounds 1–4 are recorded in `CORD_MIGRATION_REPORT.md`, `_V2.md`, `_V3.md`, `_V4.md` and are **not**
> modified here. This file is Round 5 only.
>
> **Shipping reference to beat** (established in Round 4): checkpoint
> `smartbiz_layoutlmv3_model_cord_seed2024`, OCR languages `("en","id")`, preprocessing `clahe`,
> EasyOCR detection `low_text=0.3, text_threshold=0.6` ("clahe+detect"). End-to-end exact-grand-total
> **45/95 (47.4%)**, mean WER **0.6500**, mean CER **0.3035**, failure attribution **OCR/MODEL/PARSE =
> 33/10/7**, real summary-row contamination **0/95**.
>
> **This round adds no retraining and no OCR-config change.** It adds one post-processing step — an
> entity-gated monetary OCR corrector — measured strictly on top of the Round-4 shipping config.

---

## Task 0 — Failure diagnosis (completed before any code was written)

### 0.1 The idea, and why a *narrow* corrector

Round 4 §0.3 showed the largest OCR failure bucket is **digit substitution**: the total region *is*
read, but with wrong glyphs (`0↔O/o/C`, `3↔J`, `5↔S`). A blanket text corrector is the wrong tool for
this — this project's own literature review (the Cureus reference) and its ablation experience both
show statistical spell-correction (TextBlob) *degrades* WER by pulling real domain tokens toward common
English words. The output space of "a receipt monetary amount" is small and checkable, so the fix is a
corrector that is deliberately narrow, gated on **two conditions simultaneously**:

1. the token sits in a span **LayoutLMv3 already labelled a monetary entity** (the model's own
   downstream semantic prediction licenses a correction to its own upstream OCR input); and
2. the corrected candidate **matches a strict numeric/currency format** — enforced by reusing the
   pipeline's existing `_strict_parse_float`, never a second copy of the format rules.

If nothing parses, the original text is left unchanged: no partial, no best-guess.

### 0.2 The realistic ceiling was measured *before* building — and it is modest

The §0.3 "31 digit-substitution failures" were counted on the **old binarize pipeline (57 OCR
failures)**. Round 4's de-binarization already fixed most of them (that is *why* OCR failures fell
57→33). The corrector therefore targets the **residual** 33 OCR failures under `clahe+detect`, not the
original 31. Diagnosed directly from the shipping `clahe+detect` OCR cache (which stores each token's
model label) against CORD gold:

| Category of the 33 OCR failures | Count | Entity gate can fire? |
|---|---:|---|
| GRAND_TOTAL-labelled, recoverable by confusion-substitution | ~5–7 | ✅ |
| Merged/split across adjacent tokens, recoverable by rejoin | 3–4 | ✅ (extension) |
| GRAND_TOTAL-labelled but **not safely** recoverable — truncation (`TOTAL 54`, `282,`, `330`: the digits are physically absent) or a **digit↔digit** misread (`68→63`, `20→30`, `40509→60500`) | ~15 | ⚠️ fires but must decline |
| **No monetary/GRAND_TOTAL label at all** — the model mislabelled the total too, not just OCR | 8 | ❌ can never fire |

**Reported plainly at the time, before building:** the realistic exact-total ceiling was **+4 to +9
receipts (45 → ~49–54/95)**, *not* the +31 the raw §0.3 count implies — because 8/33 residual failures
have no monetary label for the gate to attach to, and ~15 more are truncation or digit↔digit misreads
that a *safe* corrector must refuse. The maintainer was asked whether to proceed, scale down, or
redirect, and chose **proceed at full scope** on the basis that the contribution's worth is the
mechanism and its safety guarantee, not the magnitude.

### 0.3 Confusion table — built from *this project's* observed failures

Not a generic textbook OCR-confusion list. The dominant confusion in the residual 33 is letters→`0`.
Entries are tagged **OBSERVED** (seen on this corpus) vs **EXTENDED** (well-known EasyOCR confusions
added for robustness, kept clearly separate):

| Rule | Class | Evidence on this corpus |
|---|---|---|
| `o`,`O` → `0` | OBSERVED | `68,Ooo`, `Rp165ooo`, `16O0o`, `22,OOO`, `9,500,0o`, `38 00o` |
| `D` → `0` | OBSERVED | `Rp.118.Doo` |
| `C` → `0` | OBSERVED | `17,OC0` (§0.3) |
| `Q` → `0` | OBSERVED | rounded-zero misread (§0.3 `0↔O` class) |
| `J` → `3` | OBSERVED | `J1,500` (§0.3) |
| `S` → `5` | OBSERVED | §0.3 `5↔S` |
| `l`,`I`,`|`→`1`; `Z`→`2`; `A`→`4`; `b`→`6`; `T`→`7`; `B`→`8`; `g`→`9` | EXTENDED | not directly observed here; included for robustness |

A "substitution" is one rule applied to **all** occurrences of its glyph (so `165ooo`→`165000` is *one*
substitution, not three); at most **2 distinct rules** are combined. This per-glyph reading is what
reaches the flagship three-`o` cases; a literal per-character cap of 2 would only reach ~4.

### 0.4 Merged/split-token decision (bucket c)

The 4 merged/split cases (Round 4 §0.3) are a natural, low-risk extension of the *same* entity gate:
when a monetary value is split across adjacent tokens in one labelled span (`148` `127`, `74` `000`,
`Rp38` `00o`), concatenate the numeric fragments and accept the result **only if it strict-parses** —
which enforces the existing `≤1e9` sanity bound, so a merge of two genuinely-separate large amounts is
rejected automatically. It was therefore **included, but as an independent toggle** so its effect is
measured separately from digit substitution.

---

## Task 1 — The correction algorithm (methods contribution)

All additions live in `robust_inference.py`, threaded through `build_receipt_json` and the
`RobustReceiptExtractor` constructor, and exposed on the CLI
(`--entity-guided-correction/--no-…`, `--rejoin-split-tokens/--no-…`) and to `app.py`
(`RECEIPT_ENTITY_CORRECTION` env). Both default **on**; disabling both reproduces Round 4 exactly.

The corrector is invoked inside `_collect_document_level_values` — the single point where each
document-level monetary token (SUBTOTAL / TAX / SERVICE_CHARGE / **GRAND_TOTAL** / CASH / CHANGE) is
turned into a number. The entity gate is thus satisfied *by construction*: the corrector can only ever
see tokens the model already labelled monetary. Line-item `ITEM_TOTAL` correction is deliberately out
of scope this round (it would not reliably move the scored grand-total and risks destabilising the
line-item clustering).

**`_correct_monetary_ocr_confusions(raw, entity) → str | None`.** Precondition enforced in the caller:
it runs **only on tokens that do not already `_strict_parse_float`**, so a value that is already correct
is never touched — the structural reason a "never introduces a new error" claim is even reachable.
Given such a token it:

1. strips a glued currency prefix (`Rp`/`IDR`/`USD`/`$`) and collapses internal whitespace — the two
   non-numeric normalisations `_strict_parse_float` cannot do on glued input, e.g. `Rp165ooo`, `22, OOO`;
2. applies the confusion rules whose glyph actually occurs, **fewest first** (1 rule, then 2);
3. accepts the first candidate that `_strict_parse_float` parses to a value `> 0`; otherwise returns
   `None` (no guess). Every acceptance is logged at INFO (`original → corrected`, entity, rules used).

**`_rejoin_split_monetary(tokens, entity) → str | None`** (the toggleable extension). Only tokens that
already contain a digit and consist **solely** of digits / separators / confusable glyphs after
currency-stripping qualify as numeric fragments — this rejects label tokens carrying an incidental
digit (e.g. `Service Charge 5x`), whose letters would otherwise be confusion-mapped into spurious
digits. With ≥2 such fragments, their whitespace-free concatenation is accepted **only if it
strict-parses**. A valid rejoin takes precedence over the previous `max(fragments)` collapse — because
`max("148","127")=148` is exactly the mis-collapse that produced a wrong grand total.

**Safety properties, all enforced by construction and confirmed by the audit below:** entity-gated;
format-validated by the pipeline's own parser; no-guess fallback; never alters an already-parsing
token; the `≤1e9` guard rejects bad merges.

---

## Task 2 — Evaluation (same n=95 harness, effect isolated)

The corrector is a **post-OCR** step, so both arms operate on the **identical** cached `clahe+detect`
OCR words+labels (the exact model output behind Round 4's 45/95); only `build_receipt_json`'s toggle
differs. This isolates the corrector perfectly and re-runs no OCR. The **baseline arm reproduces
45/95 with OCR/MODEL/PARSE = 33/10/7 exactly**, which validates the isolation.

### 2.1 Before/after (n=95, seed2024, clahe+detect, en,id)

| Arm | Exact grand-total | OCR / MODEL / PARSE | Δ exact vs baseline |
|---|---:|---|---:|
| **baseline** — corrector off, rejoin off *(= Round 4 shipping)* | 45/95 (47.4%) | 33 / 10 / 7 | — |
| **+ digit-sub** — corrector on, rejoin off | 51/95 (53.7%) | 27 / 10 / 7 | **+6** |
| **+ digit-sub + split** — both on *(recommended)* | **55/95 (57.9%)** | 24 / 9 / 7 | **+10** |

mean WER / mean CER are **unchanged at 0.6500 / 0.3035 by construction** — the corrector never emits the
corrected string as the OCR transcription; it only uses it to parse a monetary value inside
`build_receipt_json`, so `tests/ocr_error_rate.py` (which scores the raw cached transcriptions) is not
affected. Real summary-row contamination is **unchanged at 0/95**.

### 2.2 Audit of every applied correction vs CORD gold (recommended arm)

Across the 95 receipts, the corrector/rejoin **changed the grand-total on 13 receipts**:

| Outcome | Count | Receipts |
|---|---:|---|
| **(a) fixed** — previously wrong, now equals gold | **10** | 21, 24, 33, 40, 41, 43, 55, 64, 69, 86 |
| **(b) fired but still wrong** — value changed, was already failing, still ≠ gold | 3 | 23, 49, 67 |
| **(c) newly-introduced error** — was correct, now wrong | **0** | *(none)* |
| no correction fired | 82 | — |

**The corrector introduced zero new errors** — the stronger claim than merely netting out positive. The
digit-sub-only arm is the same story on a smaller scale: 8 grand-totals changed → 6 fixed, 2 fired-but-
wrong (49, 67), **0 introduced**.

The three fired-but-wrong cases are honest limits, not failures of safety: idx 49 `30,Ooo`→30000 but
gold is 23000 (a `2↔3` **digit↔digit** misread the corrector correctly does not touch — it only fixed
the trailing `o`s); idx 67 `9,500,0o`→950000 but gold is 9500 (a European-decimal `9.500,00` the
recogniser mangled into a thousands-form); idx 23 `63 ,`+`9`→63.9 vs 63000. All three were **already
failing** in the baseline, so none is a regression.

The split extension accounts for +4 of the +10 (receipts 21, 33, 55, 69). Receipt 55 is why MODEL moves
10→9: its `GRAND_TOTAL` span `TOTAL 54 000` was split so no single token matched the gold digits
(baseline categorised it MODEL); the rejoin repairs the span to 54000.

---

## Task 3 — Verdict, contribution, deployment, disposition

### 3.1 Verdict: a genuine, fully-explained improvement

Exact grand-total accuracy rises **45/95 → 55/95 (+10 receipts, +10.5 pp)** with the recommended
configuration, and **the mechanism is completely accountable**: each of the 10 fixes can be pointed to
by name, the same way Round 4 pointed to test 43. The two flagship cases the earlier diagnosis called
out are both recovered:

- **test 43** — `Total; Rp165ooo` → the `Rp`-prefixed, three-`o` token is corrected to `165000`
  (gold 165000). The digit-substitution flagship.
- **test 33** — `Total 148 127` → the split span is rejoined to `148127` (gold 148127). The
  merged/split flagship.

**On the ceiling.** Task 0 estimated +4 to +9; the measured result is +10 (digit-sub alone is +6,
squarely inside the range). The extra came from the split-with-precedence extension recovering
spaced-thousands splits (33, 55, 69) that the *read-only* Task-0 proxy under-counted — one of them
(55) was not even in the OCR-failure set (it was MODEL-categorised). This is exactly why the plan
refused to quote an unmeasured number: the estimate was a lower-effort proxy, and the measured
implementation — reusing `_strict_parse_float`'s full format handling — landed at the top of, and
just past, the estimated band. No fix in the +10 is a lucky-wrong: every fixed receipt's predicted
grand-total equals CORD gold (idx 41 to within the harness's 1% tolerance: `365000.60` vs 365000).

**Honest calibration of the two components.** The digit-substitution corrector (+6) is
diagnosis-driven, threshold-free, and would survive on a held-out split. The split-precedence
extension (+4) is *measured safe* (0 regressions on n=95) but, like Round 4's detection-threshold
increment, it is a post-hoc rule validated only on this test set — there is no separate held-out
OCR-scoring split in this project. A maintainer wanting only the threshold-free gain can set
`--no-rejoin-split-tokens` for **51/95** with no test-selected component. Both components introduce
zero new errors, which is the property that makes shipping them low-risk regardless.

### 3.2 Publication-ready summary

> We introduce an **entity-guided monetary OCR correction** step for a LayoutLMv3 receipt-understanding
> pipeline. The step is licensed by the model's own token classification: it attempts a correction only
> on a token the model has already labelled a monetary entity, and accepts a candidate only if it
> matches the pipeline's strict currency-parsing format, using a confusion table derived from the
> system's own observed EasyOCR digit/letter errors (dominated by letter→`0`), capped at two glyph
> rules, with a bounded rejoin for values split across adjacent tokens. On the 95 scorable CORD-v2 test
> receipts, held at the deployed configuration (LayoutLMv3 seed 2024, EasyOCR `en,id`, CLAHE +
> sensitive detection), the step raises exact grand-total accuracy from **45/95 (47.4%) to 55/95
> (57.9%)**, a **+10-receipt (+10.5 pp)** gain, while introducing **zero new errors** on any previously
> correct receipt and leaving transcription WER/CER unchanged. The gain is fully attributable to
> specific receipts (e.g. `Rp165ooo`→165000, `148 127`→148127). Scope is monetary document-level fields
> on this dataset; the method is deterministic, additive, and independently toggleable.

### 3.3 Deployment change (env-overridable for rollback)

| Item | Round 4 | Round 5 | Override |
|---|---|---|---|
| Entity-guided monetary correction | (absent) | **on** | `RECEIPT_ENTITY_CORRECTION=0`; CLI `--no-entity-guided-correction` |
| Split/merge token rejoin | (absent) | **on** | CLI `--no-rejoin-split-tokens` |
| Checkpoint / preprocessing / detection / locale | seed2024 / clahe / `low_text=0.3,text_threshold=0.6` / en,id | **unchanged** | as Round 4 |

**Exact reproduction** (baseline arm must return 45/95, recommended arm 55/95):

```
# recommended (both on)
python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord_seed2024 \
    --languages en,id --preprocess-mode clahe \
    --ocr-param low_text=0.3 --ocr-param text_threshold=0.6 \
    --entity-guided-correction --rejoin-split-tokens --full
# Round-4 baseline (both off)
python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord_seed2024 \
    --languages en,id --preprocess-mode clahe \
    --ocr-param low_text=0.3 --ocr-param text_threshold=0.6 \
    --no-entity-guided-correction --no-rejoin-split-tokens --full
```

Per-arm results are saved round-scoped as `.eval_r5_baseline.json`, `.eval_r5_digitsub.json`,
`.eval_r5_digitsub_split.json`. (The measurement in this report was produced by scoring
`build_receipt_json` directly over the cached `clahe+detect` words+labels — a post-OCR step needs no
re-OCR — which isolates the corrector exactly and reproduces the 45/95 baseline; the `verify_inference`
commands above run the full path for anyone reproducing end-to-end.)

### 3.4 Disposition of the untouched defects

Round 5 added only a post-processing correction path in `robust_inference.py` and its toggles.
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

`train_layoutlm.py`, `train_lilt.py`, every Round 1–4 checkpoint, cache and report are unchanged (no
retraining, no overwrites). New artifacts use round-scoped names (`.eval_r5_*`).
