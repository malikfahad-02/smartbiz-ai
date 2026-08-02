"""
ocr_error_rate.py — WER/CER for EasyOCR against CORD's gold transcriptions.

Round 1's report claimed OCR was the accuracy ceiling but never measured it.
This quantifies that claim and tests whether OCR error actually predicts
downstream grand-total extraction failure.

Metric convention follows the standard Levenshtein formulation used by `jiwer`
and by the Cureus reference paper, so figures are directly comparable:

    WER = (S + D + I) / N      over whitespace-delimited tokens
    CER = (S + D + I) / N      over characters

where S/D/I are substitutions, deletions and insertions from the optimal
alignment, and N is the number of tokens (or characters) in the REFERENCE.
Note WER can exceed 1.0 when insertions dominate — that is correct behaviour,
not a bug, and is why the value is not clamped.

`jiwer` is deliberately not a dependency: installing packages into this
environment previously pulled an incompatible torch and broke EasyOCR. The
computation below is the same algorithm. tests/test_wer.py cross-checks against
`jiwer` automatically when it happens to be installed.

Usage:
    python tests/ocr_error_rate.py --full
    python tests/ocr_error_rate.py --full --eval-json ./.eval_easyocr_full_cord.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Sequence, Tuple, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def levenshtein_counts(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) from the optimal alignment.

    Standard DP over the edit-distance matrix with unit costs, then a backtrace
    to attribute each edit to its operation. O(len(ref) * len(hyp)).
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0

    # d[i][j] = edit distance between ref[:i] and hyp[:j]
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(
                    d[i - 1][j - 1],  # substitution
                    d[i - 1][j],      # deletion
                    d[i][j - 1],      # insertion
                )

    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def _rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    s, d, i = levenshtein_counts(ref, hyp)
    n = len(ref)
    return (s + d + i) / n if n else (0.0 if not hyp else float("inf"))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = (S+D+I)/N over whitespace tokens."""
    return _rate(reference.split(), hypothesis.split())


def char_error_rate(reference: str, hypothesis: str) -> float:
    """CER = (S+D+I)/N over characters (whitespace collapsed to single spaces)."""
    ref = re.sub(r"\s+", " ", reference).strip()
    hyp = re.sub(r"\s+", " ", hypothesis).strip()
    return _rate(list(ref), list(hyp))


def gold_transcription(ground_truth_json: str) -> str:
    """CORD's gold word sequence in annotation (reading) order."""
    gt = json.loads(ground_truth_json)
    words: List[str] = []
    for line in gt.get("valid_line", []):
        for word in line.get("words", []):
            text = (word.get("text") or "").strip()
            if text:
                words.append(text)
    return " ".join(words)


def _point_biserial(binary: List[int], continuous: List[float]) -> Tuple[float, float]:
    """Correlation between a binary outcome and a continuous predictor.

    Returns (r, p). Falls back to (nan, nan) if a group is empty.
    """
    try:
        from scipy import stats
        if len(set(binary)) < 2:
            return float("nan"), float("nan")
        r, p = stats.pointbiserialr(binary, continuous)
        # scipy returns floats; its stub types the unpacked values as tuple-covariant.
        return float(cast(float, r)), float(cast(float, p))
    except Exception:
        return float("nan"), float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use the entire test split")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--languages", default=None,
                        help="Language pack whose cache to read (default: en,id). "
                             "Selects ./.ocr_cache_<slug> unless --ocr-cache-dir is given.")
    parser.add_argument("--preprocess-mode", default="binarize",
                        help="OCR preprocessing that produced the cache (for cache-key resolution)")
    parser.add_argument("--upscale-small", action="store_true")
    parser.add_argument("--ocr-param", action="append", default=[], metavar="KEY=VAL")
    parser.add_argument("--ocr-cache-dir", default=None)
    parser.add_argument("--eval-json", default="./.eval_easyocr_full_cord.json",
                        help="Output of verify_inference.py, for the WER-vs-accuracy analysis")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    from datasets import load_dataset
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from robust_inference import parse_languages, ocr_config_slug

    languages = parse_languages(args.languages)

    def _coerce(v):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                continue
        return v

    ocr_kwargs = {}
    for spec in args.ocr_param:
        k, v = spec.split("=", 1)
        ocr_kwargs[k.strip()] = _coerce(v.strip())
    slug = ocr_config_slug(languages, args.preprocess_mode, args.upscale_small, ocr_kwargs)

    test_split = load_dataset("naver-clova-ix/cord-v2", split="test")

    # Must match the full-config-keyed directory verify_inference.py writes, or
    # this would silently measure a different config's transcriptions.
    ocr_cache = Path(args.ocr_cache_dir or f"./.ocr_cache_{slug}")
    if not ocr_cache.exists():
        print(f"[ERROR] No OCR cache at {ocr_cache}. Run:\n"
              f"  python tests/verify_inference.py --model-dir <ckpt> "
              f"--languages {','.join(languages)} --full")
        return 1
    print(f"Reading OCR cache: {ocr_cache}  (languages={languages})")

    correct_by_idx = {}
    eval_path = Path(args.eval_json)
    if eval_path.exists():
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        correct_by_idx = {r["idx"]: r["correct"] for r in data.get("records", [])}
        print(f"Loaded extraction outcomes for {len(correct_by_idx)} receipts from {eval_path}")
    else:
        print(f"[WARN] {eval_path} not found — WER-vs-accuracy correlation will be skipped.")

    total_n = len(test_split) if args.full else min(args.n, len(test_split))

    rows = []
    for idx in range(total_n):
        cache_file = ocr_cache / f"test_{idx:05d}.json"
        if not cache_file.exists():
            continue
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_langs = cached.get("languages")
        if cached_langs is not None and cached_langs != languages:
            print(f"[ERROR] {cache_file.name} was produced with languages={cached_langs} "
                  f"but this run expects {languages}. Refusing to report a mismatched WER.")
            return 1
        hyp_words = cached.get("words", [])
        hypothesis = " ".join(hyp_words)
        reference = gold_transcription(test_split[idx]["ground_truth"])
        if not reference:
            continue
        rows.append({
            "idx": idx,
            "wer": word_error_rate(reference, hypothesis),
            "cer": char_error_rate(reference, hypothesis),
            "ref_words": len(reference.split()),
            "hyp_words": len(hyp_words),
            "correct": correct_by_idx.get(idx),
        })

    if not rows:
        print("[ERROR] No receipts had both a cached OCR transcription and a gold reference.")
        return 1

    mean_wer = sum(r["wer"] for r in rows) / len(rows)
    mean_cer = sum(r["cer"] for r in rows) / len(rows)

    print(f"\n{'#':>3}  {'WER':>7}  {'CER':>7}  {'ref_w':>6}  {'hyp_w':>6}  total_ok")
    print("-" * 52)
    for r in rows:
        ok = "-" if r["correct"] is None else ("yes" if r["correct"] else "NO")
        print(f"{r['idx']:>3}  {r['wer']:>7.3f}  {r['cer']:>7.3f}  "
              f"{r['ref_words']:>6}  {r['hyp_words']:>6}  {ok:>8}")
    print("-" * 52)

    print(f"\nreceipts measured : {len(rows)}")
    print(f"mean WER          : {mean_wer:.4f}")
    print(f"mean CER          : {mean_cer:.4f}")
    print(f"median WER        : {sorted(r['wer'] for r in rows)[len(rows) // 2]:.4f}")

    scored = [r for r in rows if r["correct"] is not None]
    if scored and len({r["correct"] for r in scored}) == 2:
        ok_wer = [r["wer"] for r in scored if r["correct"]]
        bad_wer = [r["wer"] for r in scored if not r["correct"]]
        print(f"\n--- Does OCR error predict extraction failure? (n={len(scored)}) ---")
        print(f"  mean WER, total CORRECT ({len(ok_wer):>3} receipts): {sum(ok_wer)/len(ok_wer):.4f}")
        print(f"  mean WER, total WRONG   ({len(bad_wer):>3} receipts): {sum(bad_wer)/len(bad_wer):.4f}")
        r, p = _point_biserial([0 if s["correct"] else 1 for s in scored],
                               [s["wer"] for s in scored])
        print(f"  point-biserial r(WER, failure) = {r:.4f}   p = {p:.4g}   n = {len(scored)}")
        if r == r:  # not NaN
            strength = ("negligible" if abs(r) < 0.1 else "weak" if abs(r) < 0.3
                        else "moderate" if abs(r) < 0.5 else "strong")
            print(f"  -> {strength} correlation")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "mean_wer": mean_wer, "mean_cer": mean_cer, "n": len(rows), "rows": rows,
        }, indent=2), encoding="utf-8")
        print(f"\nPer-receipt WER/CER -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
