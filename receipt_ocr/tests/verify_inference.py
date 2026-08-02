"""
verify_inference.py — end-to-end grand-total accuracy on the CORD test split.

Runs the production path (EasyOCR -> LayoutLMv3 -> build_receipt_json) and scores
grand_total against CORD's printed total, categorizing every mismatch by which
pipeline stage caused it.

Only receipts carrying a `total.total_price` annotation can be scored. That is
95 of the 100 CORD test receipts — indices 9, 37, 39, 57, 76 lack it entirely.

EasyOCR transcriptions are cached to --ocr-cache-dir so tests/ocr_error_rate.py
can reuse them instead of re-running OCR over the whole split.

Usage:
    python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model_cord --full
    python tests/verify_inference.py --model-dir ./smartbiz_layoutlmv3_model --n 12
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.ERROR, format="[%(levelname)s] %(message)s")

from robust_inference import (  # noqa: E402
    _canonical_entity,
    _label_parts,
    _strict_parse_float,
    build_receipt_json,
    normalize_bbox,
)

# Row labels that must never appear as a product name.
_SUMMARY_MARKERS = (
    "sub total", "subtotal", "grand total", "total", "tax", "ppn", "pb1",
    "service", "cash", "change", "tunai", "kembali",
)

# Failure categories, checked in this order; each mismatch gets exactly one.
CAT_OCR = "OCR"            # total token never read by EasyOCR
CAT_MODEL = "MODEL"        # token read, but not labelled GRAND_TOTAL
CAT_PARSE = "PARSE"        # token read and labelled, value still wrong


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", " ", (text or "").lower())).strip()


def _digits(text: str) -> str:
    """Digit-only form, for comparing numbers across separator noise."""
    return re.sub(r"\D", "", text or "")


def _ground_truth_total(ground_truth_json: str) -> float | None:
    """Read the printed total from CORD's total.total_price annotation."""
    gt = json.loads(ground_truth_json)
    for line in gt.get("valid_line", []):
        if line.get("category") != "total.total_price":
            continue
        text = " ".join(w.get("text", "") for w in line.get("words", []))
        value = _strict_parse_float(text)
        if value is None:
            for word in line.get("words", []):
                value = _strict_parse_float(word.get("text", ""))
                if value is not None and value > 0:
                    break
        if value is not None and value > 0:
            return value
    return None


def _categorize_failure(truth: float, words: list[str], labels: list[str]) -> str:
    """Attribute a grand_total mismatch to the stage that caused it.

    Decidable from data already computed — not a judgement call:
      OCR   : no EasyOCR token's digits match the true total's digits
      MODEL : such a token exists, but carries no GRAND_TOTAL label
      PARSE : the token exists and is labelled, so the error is downstream
              (cluster assignment or _strict_parse_float disagreement)
    """
    truth_digits = _digits(f"{truth:.0f}")

    matched_idx = [
        i for i, w in enumerate(words)
        if _digits(w) == truth_digits and truth_digits
    ]
    if not matched_idx:
        return CAT_OCR

    for i in matched_idx:
        if _canonical_entity(_label_parts(labels[i])[1]) == "GRAND_TOTAL":
            return CAT_PARSE
    return CAT_MODEL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--n", type=int, default=12, help="Receipts to score (ignored with --full)")
    parser.add_argument("--full", action="store_true", help="Score the entire test split")
    parser.add_argument("--cache-dir", default="./.cord_cache")
    parser.add_argument("--ocr-cache-dir", default=None,
                        help="Where to cache EasyOCR transcriptions. Defaults to "
                             "./.ocr_cache_<languages>, which keys the cache by locale "
                             "so runs with different language packs cannot collide.")
    parser.add_argument("--refresh-ocr-cache", action="store_true",
                        help="Overwrite cached transcriptions instead of reusing them.")
    parser.add_argument("--languages", default=None,
                        help="Comma-separated EasyOCR language packs (default: en,id)")
    parser.add_argument("--dual-ocr", action="store_true")
    parser.add_argument("--preprocess-mode", default="binarize",
                        help="OCR preprocessing: binarize (default/shipping), clahe, gray, none")
    parser.add_argument("--upscale-small", action="store_true",
                        help="Lanczos-upscale images whose long side < 1000px before OCR")
    parser.add_argument("--ocr-param", action="append", default=[], metavar="KEY=VAL",
                        help="EasyOCR readtext override, e.g. --ocr-param mag_ratio=1.5 "
                             "(repeatable). Values are parsed as int/float/str.")
    parser.add_argument("--json-out", default=None, help="Write per-receipt results as JSON")
    parser.add_argument("--entity-guided-correction", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Round 5 entity-gated monetary OCR correction. Unset uses the "
                             "library default; pass --no-entity-guided-correction to reproduce "
                             "the Round 4 baseline (isolates the corrector's effect).")
    parser.add_argument("--rejoin-split-tokens", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Round 5 split/merge rejoin of monetary tokens (independent toggle).")
    args = parser.parse_args()

    from robust_inference import (DEFAULT_ENTITY_GUIDED_CORRECTION,
                                  DEFAULT_REJOIN_SPLIT_TOKENS)
    egc = (DEFAULT_ENTITY_GUIDED_CORRECTION if args.entity_guided_correction is None
           else args.entity_guided_correction)
    rej = (DEFAULT_REJOIN_SPLIT_TOKENS if args.rejoin_split_tokens is None
           else args.rejoin_split_tokens)
    print(f"Entity-guided correction: {egc}  |  rejoin-split-tokens: {rej}")

    from datasets import load_dataset
    from robust_inference import RobustReceiptExtractor, parse_languages, ocr_config_slug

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
        if "=" not in spec:
            print(f"[ERROR] --ocr-param must be KEY=VAL, got {spec!r}")
            return 1
        k, v = spec.split("=", 1)
        ocr_kwargs[k.strip()] = _coerce(v.strip())

    print("Loading CORD test split ...")
    test_split = load_dataset("naver-clova-ix/cord-v2", split="test")

    cache = Path(args.cache_dir) / "test"
    cache.mkdir(parents=True, exist_ok=True)

    # Key the OCR cache by locale. Without this, re-running after a language
    # change silently reuses the previous locale's transcriptions — which would
    # make ocr_error_rate.py report the OLD WER and make a real improvement look
    # like no change at all.
    # Round 4: key the cache by the FULL OCR config (locale + preprocessing +
    # readtext overrides), not just locale, or a new config would silently reuse
    # a different config's transcriptions and report the wrong WER.
    slug = ocr_config_slug(languages, args.preprocess_mode, args.upscale_small, ocr_kwargs)
    ocr_config = {"languages": languages, "preprocess_mode": args.preprocess_mode,
                  "upscale_small": args.upscale_small, "ocr_kwargs": ocr_kwargs}
    ocr_cache = Path(args.ocr_cache_dir or f"./.ocr_cache_{slug}")
    ocr_cache.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_dir} ...")
    print(f"EasyOCR languages: {languages}")
    print(f"OCR config: mode={args.preprocess_mode} upscale={args.upscale_small} "
          f"readtext={ocr_kwargs or '{}'}  -> slug={slug}")
    print(f"OCR cache: {ocr_cache}"
          f"{' (refreshing)' if args.refresh_ocr_cache else ''}")
    extractor = RobustReceiptExtractor(
        model_dir=args.model_dir,
        easyocr_languages=languages,
        dual_ocr=args.dual_ocr,
        preprocess_mode=args.preprocess_mode,
        upscale_small=args.upscale_small,
        ocr_readtext_kwargs=ocr_kwargs,
    )
    print(f"Model labels: {len(set(extractor.id2label.values()))}\n")

    total_n = len(test_split) if args.full else min(args.n, len(test_split))

    header = (f"{'#':>3}  {'truth':>12}  {'predicted':>12}  {'err%':>8}  "
              f"{'items':>5}  {'cause':>6}  contaminated")
    print(header)
    print("-" * len(header))

    exact = 0
    scored = 0
    unscorable = []
    contaminated = 0
    causes = {CAT_OCR: 0, CAT_MODEL: 0, CAT_PARSE: 0}
    records = []

    for idx in range(total_n):
        example = test_split[idx]
        truth = _ground_truth_total(example["ground_truth"])
        if truth is None:
            unscorable.append(idx)
            continue

        image_path = cache / f"test_{idx:05d}.png"
        if not image_path.exists():
            image = example["image"]
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(image_path, format="PNG")

        try:
            # Mirror extractor.extract() so the OCR words/labels can be cached
            # and reused for failure categorization and for WER/CER in Task 3.
            pil = extractor._open_image(str(image_path))
            width, height = pil.size
            words, abs_boxes = extractor._run_easyocr(str(image_path))
            if not words:
                boxes, labels, result = [], [], {"grand_total": 0.0, "line_items": []}
            else:
                boxes = [normalize_bbox(b, width, height) for b in abs_boxes]
                labels, truncated = extractor._predict_word_labels(pil, words, boxes)
                result = build_receipt_json(words, boxes, labels, truncated=truncated,
                                            entity_guided_correction=egc,
                                            rejoin_split_tokens=rej)

            ocr_file = ocr_cache / f"test_{idx:05d}.json"
            if args.refresh_ocr_cache or not ocr_file.exists():
                ocr_file.write_text(
                    json.dumps({"words": words, "boxes": boxes, "labels": labels,
                                "languages": languages, "ocr_config": ocr_config}),
                    encoding="utf-8",
                )
        except Exception as exc:
            print(f"{idx:>3}  {truth:>12,.0f}  {'ERROR':>12}  {str(exc)[:40]}")
            continue

        predicted = float(result.get("grand_total") or 0.0)
        items = result.get("line_items", [])

        bad = [i["product_name"] for i in items
               if any(m in _norm(i.get("product_name", "")) for m in _SUMMARY_MARKERS)]
        if bad:
            contaminated += 1

        err = abs(predicted - truth) / truth * 100 if truth else float("inf")
        ok = err < 1.0
        cause = ""
        if ok:
            exact += 1
        else:
            cause = _categorize_failure(truth, words, labels)
            causes[cause] += 1
        scored += 1

        records.append({
            "idx": idx, "truth": truth, "predicted": predicted,
            "err_pct": err, "correct": ok, "cause": cause,
            "n_items": len(items), "contaminated": bad,
        })

        print(f"{idx:>3}  {truth:>12,.0f}  {predicted:>12,.0f}  {err:>7.1f}%  "
              f"{len(items):>5}  {cause:>6}  {', '.join(bad) if bad else '-'}")

    print("-" * len(header))
    if scored:
        print(f"\nmodel_dir                : {args.model_dir}")
        print(f"receipts in split        : {total_n}")
        print(f"unscorable (no total ann): {len(unscorable)}  {unscorable}")
        print(f"receipts scored          : {scored}")
        print(f"grand_total within 1%    : {exact}/{scored}  ({100.0 * exact / scored:.1f}%)")
        print(f"receipts with summary row: {contaminated}/{scored}")
        mismatches = scored - exact
        print(f"\nfailure attribution ({mismatches} mismatches):")
        for cat in (CAT_OCR, CAT_MODEL, CAT_PARSE):
            pct = 100.0 * causes[cat] / mismatches if mismatches else 0.0
            print(f"  {cat:<6}: {causes[cat]:>3}  ({pct:.1f}%)")
        assert sum(causes.values()) == mismatches, "categories must sum to mismatches"
        print("  [check] categories sum to mismatch count")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "model_dir": args.model_dir, "scored": scored, "exact": exact,
            "unscorable": unscorable, "causes": causes, "records": records,
        }, indent=2), encoding="utf-8")
        print(f"\nPer-receipt results -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
