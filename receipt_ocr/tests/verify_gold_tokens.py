"""
verify_gold_tokens.py — isolate model quality from OCR quality.

tests/verify_inference.py runs the full production path (EasyOCR -> model), so a
bad number there can come from either stage. This script feeds the model CORD's
GOLD words/boxes instead, keeping build_receipt_json identical. Comparing the
two runs attributes the remaining error to OCR vs the model.

Usage:
    python tests/verify_gold_tokens.py --model-dir ./smartbiz_layoutlmv3_model_cord
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.ERROR)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import (  # noqa: E402
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
)

from dataset_prep import _extract_tokens_from_valid_line  # noqa: E402
from robust_inference import build_receipt_json, _strict_parse_float  # noqa: E402
from tests.verify_inference import _ground_truth_total, _norm, _SUMMARY_MARKERS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--n", type=int, default=12, help="Receipts to score (ignored with --full)")
    parser.add_argument("--full", action="store_true", help="Score the entire test split")
    parser.add_argument("--cache-dir", default="./.cord_cache")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    test_split = load_dataset("naver-clova-ix/cord-v2", split="test")
    cache = Path(args.cache_dir) / "test"
    cache.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = LayoutLMv3Processor.from_pretrained(args.model_dir, apply_ocr=False)
    model = cast(Any, LayoutLMv3ForTokenClassification.from_pretrained(args.model_dir)).to(device)
    model.eval()
    id2label = {int(k): v for k, v in (model.config.id2label or {}).items()}

    header = f"{'#':>3}  {'truth':>12}  {'predicted':>12}  {'err%':>8}  {'items':>5}  contaminated"
    print(f"\nGOLD-TOKEN evaluation (EasyOCR bypassed) — {args.model_dir}")
    print(header)
    print("-" * len(header))

    exact = 0
    scored = 0
    contaminated = 0
    unscorable = []
    records = []

    total_n = len(test_split) if args.full else min(args.n, len(test_split))
    for idx in range(total_n):
        example = test_split[idx]
        truth = _ground_truth_total(example["ground_truth"])
        if truth is None:
            unscorable.append(idx)
            continue

        image = example["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size

        payload = json.loads(example["ground_truth"])
        tokens = _extract_tokens_from_valid_line(payload, width, height)
        words = [t["text"] for t in tokens if t.get("text") and t.get("bbox")]
        boxes = [t["bbox"] for t in tokens if t.get("text") and t.get("bbox")]
        if not words:
            continue

        encoding = processor(
            images=image, text=words, boxes=boxes,
            truncation=True, padding="max_length", max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in encoding.items()}).logits
        pred_ids = logits.argmax(-1)[0].cpu().tolist()
        word_ids = encoding.word_ids(batch_index=0)

        labels = ["O"] * len(words)
        prev = None
        for tok_idx, w_idx in enumerate(word_ids):
            if w_idx is None or w_idx == prev:
                continue
            labels[w_idx] = id2label.get(int(pred_ids[tok_idx]), "O")
            prev = w_idx

        result = build_receipt_json(words, boxes, labels)
        predicted = float(result.get("grand_total") or 0.0)
        items = result.get("line_items", [])
        bad = [i["product_name"] for i in items
               if any(m in _norm(i.get("product_name", "")) for m in _SUMMARY_MARKERS)]
        if bad:
            contaminated += 1

        err = abs(predicted - truth) / truth * 100 if truth else float("inf")
        ok = err < 1.0
        if ok:
            exact += 1
        scored += 1
        records.append({"idx": idx, "truth": truth, "predicted": predicted,
                        "err_pct": err, "correct": ok, "n_items": len(items)})
        print(f"{idx:>3}  {truth:>12,.0f}  {predicted:>12,.0f}  {err:>7.1f}%  "
              f"{len(items):>5}  {', '.join(bad) if bad else '-'}")

    print("-" * len(header))
    if scored:
        print(f"\nreceipts in split        : {total_n}")
        print(f"unscorable (no total ann): {len(unscorable)}  {unscorable}")
        print(f"receipts scored          : {scored}")
        print(f"grand_total within 1%    : {exact}/{scored}  ({100.0 * exact / scored:.1f}%)")
        print(f"receipts with summary row: {contaminated}/{scored}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "model_dir": args.model_dir, "scored": scored, "exact": exact,
            "unscorable": unscorable, "records": records,
        }, indent=2), encoding="utf-8")
        print(f"\nPer-receipt results -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
