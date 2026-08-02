from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFile, ImageFont

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

LABEL_COLORS = {
    # --- line-item level (greens / blues / oranges) ---
    "PRODUCT": (46, 204, 113),
    "PRODUCT_NAME": (46, 204, 113),
    "QUANTITY": (52, 152, 219),
    "QTY": (52, 152, 219),
    "UNIT_PRICE": (230, 126, 34),
    "TOTAL_PRICE": (231, 76, 60),
    "ITEM_TOTAL": (231, 76, 60),
    # --- header ---
    "STORE_NAME": (155, 89, 182),
    "DATE": (26, 188, 156),
    # --- document level (added with the CORD schema; warm/violet tones so
    #     summary rows are visually distinct from line items in the audit PNGs) ---
    "SUBTOTAL": (241, 196, 15),
    "TAX": (211, 84, 0),
    "SERVICE_CHARGE": (192, 57, 43),
    "GRAND_TOTAL": (142, 68, 173),
    "CASH": (127, 140, 141),
    "CHANGE": (44, 62, 80),
    "O": (149, 165, 166),
}


def _safe_open_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as img:
        return img.convert("RGB")


def _find_image_for_json(image_dir: Path, json_stem: str) -> Optional[Path]:
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{json_stem}{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _find_image_by_numeric_id(image_dir: Path, image_id: int) -> Optional[Path]:
    target = f"{image_id:05d}"
    for candidate in image_dir.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        digits = "".join(ch for ch in candidate.stem if ch.isdigit())
        if digits and digits.zfill(5).endswith(target):
            return candidate

    return None


def _resolve_image_for_payload(image_dir: Path, json_stem: str, payload: Dict[str, Any]) -> Optional[Path]:
    direct = _find_image_for_json(image_dir, json_stem)
    if direct is not None:
        return direct

    meta = payload.get("meta") if isinstance(payload, dict) else None
    if isinstance(meta, dict):
        image_id = meta.get("image_id")
        if isinstance(image_id, int):
            by_id = _find_image_by_numeric_id(image_dir, image_id)
            if by_id is not None:
                return by_id

    return None


# Single source of truth: this module previously kept its own divergent copy of
# the category→entity mapping, so audit visualisations silently disagreed with
# the labels actually used for training. Import the shared one instead.
from dataset_prep import _map_category_to_entity, report_category_mapping  # noqa: E402


def _label_parts(label: str) -> Tuple[str, str]:
    if not label:
        return "", "O"
    if "-" in label:
        prefix, entity = label.split("-", 1)
        return prefix.upper(), entity.upper()
    return "B", label.upper()


def _quad_to_bbox(quad: Dict[str, Any]) -> Optional[List[int]]:
    try:
        xs = [float(quad[k]) for k in ("x1", "x2", "x3", "x4")]
        ys = [float(quad[k]) for k in ("y1", "y2", "y3", "y4")]
    except (KeyError, TypeError, ValueError):
        return None

    x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    return [x0, y0, x1, y1]


def _token_text(token: Dict[str, Any]) -> str:
    for key in ("text", "word", "token", "value", "transcript"):
        value = token.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _token_label(token: Dict[str, Any]) -> str:
    for key in ("label", "ner_tag", "tag", "entity"):
        value = token.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "O"


def _token_bbox(token: Dict[str, Any]) -> Optional[List[int]]:
    raw = token.get("bbox") or token.get("box") or token.get("bounding_box")
    if raw is None and isinstance(token.get("points"), list):
        raw = token.get("points")

    if isinstance(raw, dict):
        try:
            x = float(raw.get("x", 0))
            y = float(raw.get("y", 0))
            w = float(raw.get("width", 0))
            h = float(raw.get("height", 0))
            return [int(x), int(y), int(x + w), int(y + h)]
        except (TypeError, ValueError):
            return None

    if isinstance(raw, list) and raw:
        if isinstance(raw[0], (list, tuple)):
            xs = [float(pt[0]) for pt in raw if len(pt) >= 2]
            ys = [float(pt[1]) for pt in raw if len(pt) >= 2]
            if not xs or not ys:
                return None
            return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]

        if len(raw) >= 4:
            try:
                return [int(float(raw[0])), int(float(raw[1])), int(float(raw[2])), int(float(raw[3]))]
            except (TypeError, ValueError):
                return None

    return None


def _extract_tokens(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []

    for key in ("tokens", "words", "annotations", "items", "entities"):
        value = payload.get(key)
        if isinstance(value, list):
            return value

    if isinstance(payload.get("ocr"), dict):
        ocr = payload["ocr"]
        for key in ("tokens", "words", "lines"):
            value = ocr.get(key)
            if isinstance(value, list):
                return value

    return []


def _extract_labeled_tokens(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    valid_line = payload.get("valid_line")
    if isinstance(valid_line, list):
        tokens: List[Dict[str, Any]] = []
        for line in valid_line:
            if not isinstance(line, dict):
                continue

            entity = _map_category_to_entity(str(line.get("category", "")))
            words = line.get("words")
            if not isinstance(words, list):
                continue

            for idx, word in enumerate(words):
                if not isinstance(word, dict):
                    continue

                text = str(word.get("text", "")).strip()
                quad = word.get("quad")
                if not text or not isinstance(quad, dict):
                    continue

                bbox = _quad_to_bbox(quad)
                if bbox is None:
                    continue

                if entity == "O":
                    label = "O"
                else:
                    prefix = "B" if idx == 0 else "I"
                    label = f"{prefix}-{entity}"

                tokens.append({"text": text, "label": label, "bbox": bbox})

        if tokens:
            return tokens

    fallback_tokens = []
    for token in _extract_tokens(payload):
        if not isinstance(token, dict):
            continue

        text = _token_text(token)
        label = _token_label(token)
        bbox = _token_bbox(token)

        if not text or bbox is None:
            continue

        fallback_tokens.append({"text": text, "label": label, "bbox": bbox})

    return fallback_tokens


def _draw_labeled_boxes(image: Image.Image, tokens: List[Dict[str, Any]], image_name: str) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()

    for token in tokens:
        text = token["text"]
        label = token["label"]
        box = token["bbox"]

        _, entity = _label_parts(label)
        color = LABEL_COLORS.get(entity, LABEL_COLORS["O"])

        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        label_text = f"{entity}:{text[:18]}"
        text_box = draw.textbbox((x0, max(0, y0 - 13)), label_text, font=font)
        draw.rectangle(text_box, fill=(0, 0, 0))
        draw.text((x0, max(0, y0 - 13)), label_text, fill=color, font=font)

    legend_items = [
        "PRODUCT_NAME", "QUANTITY", "UNIT_PRICE", "ITEM_TOTAL",
        "SUBTOTAL", "TAX", "SERVICE_CHARGE", "GRAND_TOTAL", "CASH", "CHANGE",
        "STORE_NAME", "DATE",
    ]

    legend_y = 10
    # Height is derived from the legend length — it was hardcoded to 6 rows and
    # would have clipped the document-level entities added with the CORD schema.
    draw.rectangle(
        [8, legend_y - 2, 270, legend_y + 14 + (14 * len(legend_items))],
        fill=(0, 0, 0),
    )
    draw.text((12, legend_y), f"AUDIT: {image_name}", fill=(255, 255, 255), font=font)

    for i, key in enumerate(legend_items, start=1):
        color = LABEL_COLORS.get(key, (255, 255, 255))
        draw.text((12, legend_y + i * 14), key, fill=color, font=font)

    return out


def audit_training_data(
    train_json_dir: str,
    train_image_dir: str,
    output_dir: str,
    sample_size: int = 30,
    random_seed: int = 42,
) -> Dict[str, Any]:
    json_dir = Path(train_json_dir)
    image_dir = Path(train_image_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not json_dir.exists() or not image_dir.exists():
        raise FileNotFoundError(f"Dataset paths not found: {json_dir} | {image_dir}")

    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {json_dir}")

    if sample_size > 0 and len(json_files) > sample_size:
        rng = random.Random(random_seed)
        json_files = sorted(rng.sample(json_files, sample_size), key=lambda p: p.name)

    summary: Dict[str, Any] = {
        "audited_files": 0,
        "missing_images": 0,
        "empty_annotations": 0,
        "label_counts": {},
        "outputs": [],
    }

    for json_file in json_files:
        with json_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        image_path = _resolve_image_for_payload(image_dir, json_file.stem, payload)
        if image_path is None:
            summary["missing_images"] += 1
            continue

        tokens = _extract_labeled_tokens(payload)
        if not tokens:
            summary["empty_annotations"] += 1
            continue

        image = _safe_open_image(image_path)
        annotated = _draw_labeled_boxes(image, tokens, image_path.name)

        save_path = out_dir / f"{json_file.stem}_audit.png"
        annotated.save(save_path)

        summary["audited_files"] += 1
        summary["outputs"].append(str(save_path))

        for token in tokens:
            _, entity = _label_parts(token["label"])
            summary["label_counts"][entity] = summary["label_counts"].get(entity, 0) + 1

    summary_path = out_dir / "audit_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual audit for receipt LayoutLM training labels")
    parser.add_argument("--train-json-dir", default="./dataset/train/json")
    parser.add_argument("--train-image-dir", default="./dataset/train/image")
    parser.add_argument("--output-dir", default="./dataset_audit")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = audit_training_data(
        train_json_dir=args.train_json_dir,
        train_image_dir=args.train_image_dir,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        random_seed=args.seed,
    )

    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
