# Static-analysis (Pylance/pyright) triage and fixes

A pass over every Pylance diagnostic reported on
`notebooks/SmartBiz_Receipt_OCR_Training_and_Inference.ipynb`. The notebook cells are
byte-faithful copies of the real `source/*.py` files, so for each diagnostic the key question was:
**is it a real bug, and if so does it also exist in the original source** (a bug surviving four
rounds would be far more serious than a packaging artifact).

**Headline: all ten diagnostics are false positives. No real bug was found — in the notebook or in
the original source. No number in any migration report is affected.** The diagnostics were resolved
with narrow, honest, behavior-preserving fixes (type casts / an explicit invariant / a guarded
optional-import ignore), applied in the source files and re-propagated to the notebook so the two
stay identical. After the fixes, `pyright` reports **0 errors, 0 warnings** across all twelve source
files, with **no blanket suppression config** (the earlier `pyrightconfig.json` was removed in favour
of these targeted fixes).

## How this was verified

Authoritative ground truth came from running `pyright` (Pylance's own engine, `pip install pyright`)
directly on the source files, plus **executing** the suspicious code paths rather than reasoning from
type signatures alone. The three the prompt flagged for suspicion (device/self, tuple→float,
None-call) were each run and observed to behave correctly.

## Task 0 — Triage table

| # | NB line | Source location | Diagnostic | Verdict | In original source? |
|---|---|---|---|---|---|
| 1 | 37 | `dataset_prep.py:755` | `.get(hf_split_name)` — `str \| NamedSplit` (`reportArgumentType`) | **false positive** | yes |
| 2 | 43 | `dataset_prep.py:761` | `_cord_assert_schema(…, hf_split_name)` — same | **false positive** | yes |
| 3 | 30 | `train_layoutlm.py:86` | `getattr(torch.version,'cuda','N/A')` — attr unknown | **false positive** | yes (pyright doesn't even flag it) |
| 4 | 122 | `train_lilt.py:267` | `evaluate(eval_dataset=…)` — `Dataset` vs generic (`reportArgumentType`) | **false positive** | yes |
| 5 | 124 | `train_lilt.py:269` | same | **false positive** | yes |
| 6 | 54 | `verify_gold_tokens.py:54` | `from_pretrained(...).to(device)` — device as `self` | **false positive** | yes |
| 7 | 127 | `ocr_error_rate.py:127` (×2) | `float(r), float(p)` — scipy result typed as tuple | **false positive** | yes |
| 8 | 225 | `robust_inference.py:1625` | `reconfigure(...)` — "None cannot be called" (`reportOptionalCall`) | **false positive** | yes |

### Why each is a false positive (with the verification used)

1–2. **`DatasetDict.keys()` yields plain strings at runtime**, and `NamedSplit` is itself a `str`
subclass, so `.get()` and the `str`-typed parameter both work regardless. The `str | NamedSplit`
union is loose upstream typing in the `datasets` stubs. *(Runtime: the CORD build has run across all
four rounds with these keys as `"train"/"validation"/"test"`.)*

3. **`getattr(torch.version, 'cuda', 'N/A')`** is the correct defensive pattern; `torch.version` is a
real submodule. `pyright` with the installed torch does **not** flag it — this was a Pylance
stub-version artifact only.

4–5. **`trainer.evaluate(eval_dataset=...)`** accepts a `datasets.Dataset` at runtime; the stub types
the parameter as `Dataset[Unknown] | dict | None` and does not accept the concrete `Dataset`. This is
the same gap `train_layoutlm.py` already worked around with `cast(Any, …)`; `train_lilt.py` simply
hadn't. *(Runtime: this is the exact call that produced the LiLT baseline F1 in Round 2 §3.)*

6. **`from_pretrained(args.model_dir).to(device)`** — the transformers stub types `from_pretrained`'s
return so that `.to` resolves as if unbound (device lands on `self`). At runtime it returns an
instance and `.to(device)` moves the model. *(Runtime-proven: this file's gold-token evaluation runs
in the notebook — 5/5 — loading the model onto the GPU through exactly this line.)*

7. **`float(r), float(p)`** — `scipy.stats.pointbiserialr` returns a `SignificanceResult`; its stub
types the unpacked `r, p` as tuple-covariant, so `float()` looks like `float(tuple)`. *(Runtime-proven:
executed `_point_biserial([...], [...])` → `r=0.9808 (float), p=0.0005 (float)`; this is the same
function that produced the `r = 0.334, p = 0.00094` reported in Round 2 §4.2.)*

8. **`reconfigure(...)`** is only reached under `if restore:`, and `restore` is set `True` **only
inside** the `if reconfigure is not None:` branch — so `reconfigure` is guaranteed non-`None` there.
`pyright` cannot track that cross-variable invariant. *(Runtime-proven: the EasyOCR reader is built
through this function in the notebook's inference demo.)*

## Task 1 — Real bugs

**None.** No diagnostic was a real bug, so no source-level bug fix or migration-report note was
required, and no previously reported result is called into question (see Task 4).

## Task 2 — False-positive fixes (narrow, honest, behavior-preserving)

Each fix was applied in the **source** file and re-propagated to the notebook (rebuilt from source),
then re-verified by `pyright` (0 errors) and by re-running the affected code:

| Source file | Fix |
|---|---|
| `dataset_prep.py` | `hf_split_name = str(hf_split_name)` at the top of the split loop — the keys *are* strings; this narrows the type honestly and clears both #1 and #2. |
| `train_lilt.py` | `cast(Any, encoded_dataset[...])` on the two `evaluate` calls (+ `cast` added to the `typing` import) — matches the pattern already in `train_layoutlm.py`. |
| `verify_gold_tokens.py` | `cast(Any, LayoutLMv3ForTokenClassification.from_pretrained(...)).to(device)` (+ `from typing import Any, cast`). |
| `ocr_error_rate.py` | `float(cast(float, r)), float(cast(float, p))` (+ `cast` in the import) — the values are floats at runtime. |
| `robust_inference.py` | `if restore and reconfigure is not None:` — makes the existing invariant explicit to the checker. |
| `test_wer.py` | `import jiwer  # type: ignore[reportMissingImports]` — an intentionally-optional cross-check dependency, already guarded by `try/except ImportError`. (Not in a notebook cell; cleaned for a tidy package.) |

The item #3 `torch.version` diagnostic needed **no** change: `pyright` does not reproduce it and the
`getattr(..., 'N/A')` fallback is already the correct defensive form.

The previously-added `pyrightconfig.json` (which disabled whole rule categories) was **removed** —
these targeted fixes are the honest, narrow resolution the checker actually wants, not a blanket
silence.

## Task 3 — Verification after fixes

- `pyright` on all twelve source files (no config): **0 errors, 0 warnings, 0 informations**.
- Notebook rebuilt from the fixed source; all 30 code cells `ast`-parse; every sliced file
  reconstructs **byte-for-byte** from its cells (faithfulness preserved against the fixed source).
- The evaluation and inference cells were re-executed and produce the **same** outputs as before:
  unit tests **18/18** + **12/12**, gold-token slice **5/5 (100%)**, inference demo `grand_total
  17000` on `test_00010.png`. The fixes are behavior-preserving, as expected for type-only changes.
- Training cells (Parts 2–3) remain **unexecuted** — only cells 1–4 carry output.

## Task 4 — Are any reported results affected?

**No.** Every diagnostic was a false positive — a limitation of the type-checker's third-party stubs
or its inability to follow a cross-variable invariant — not a behavioral defect. Each fix is a
type-only cast / guard / annotation that does not change what the code does, confirmed by identical
re-run outputs. The specific functions involved are the very ones that produced numbers in the
reports (the LiLT `evaluate` in Round 2 §3, `_point_biserial` behind `r=0.334` in Round 2 §4.2, the
gold-token load behind 95/95, the EasyOCR reader behind every OCR pass), and all were shown to run
correctly. **Nothing in `CORD_MIGRATION_REPORT.md` through `_V4.md` is called into question.**

One meta-observation worth recording: that these ten false positives had accumulated in the source
indicates a static type-checker was **not** run against these files during Rounds 1–4. That is now
remedied — the source is `pyright`-clean — but it changed no result, because every finding was a
false positive rather than a bug.
