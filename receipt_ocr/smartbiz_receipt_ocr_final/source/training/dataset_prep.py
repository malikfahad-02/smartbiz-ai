from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict
from PIL import Image, ImageFile
from transformers import LayoutLMv3Processor

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def normalize_bbox(bbox: List[float], width: int, height: int) -> List[int]:
    """Normalize absolute bbox coordinates to LayoutLM 0-1000 scale."""
    x0, y0, x1, y1 = bbox
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]

    x0 = int(max(0, min(1000, round(1000 * (x0 / width)))))
    y0 = int(max(0, min(1000, round(1000 * (y0 / height)))))
    x1 = int(max(0, min(1000, round(1000 * (x1 / width)))))
    y1 = int(max(0, min(1000, round(1000 * (y1 / height)))))

    # Ensure valid ordering after clipping.
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def _safe_open_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as img:
        return img.convert("RGB")


def _find_image_for_json(image_dir: Path, json_stem: str) -> Path:
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{json_stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image found for JSON stem '{json_stem}' in {image_dir}")


def _find_image_by_numeric_id(image_dir: Path, image_id: int) -> Optional[Path]:
    target = f"{image_id:05d}"
    pattern = re.compile(r"(\d+)")

    for candidate in image_dir.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        matches = pattern.findall(candidate.stem)
        if not matches:
            continue
        if matches[-1].zfill(5) == target:
            return candidate
    return None


def _resolve_image_for_payload(image_dir: Path, json_stem: str, payload: Dict[str, Any]) -> Optional[Path]:
    try:
        return _find_image_for_json(image_dir, json_stem)
    except FileNotFoundError:
        pass

    meta = payload.get("meta") if isinstance(payload, dict) else None
    if isinstance(meta, dict):
        image_id = meta.get("image_id")
        if isinstance(image_id, int):
            candidate = _find_image_by_numeric_id(image_dir, image_id)
            if candidate is not None:
                return candidate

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

    # Common nested variants.
    if isinstance(payload.get("ocr"), dict):
        for key in ("tokens", "words", "lines"):
            value = payload["ocr"].get(key)
            if isinstance(value, list):
                return value

    return []


def _quad_to_bbox(quad: Dict[str, Any], width: int, height: int) -> Optional[List[int]]:
    try:
        xs = [float(quad[k]) for k in ("x1", "x2", "x3", "x4")]
        ys = [float(quad[k]) for k in ("y1", "y2", "y3", "y4")]
    except (KeyError, TypeError, ValueError):
        return None
    return normalize_bbox([min(xs), min(ys), max(xs), max(ys)], width, height)


# ---------------------------------------------------------------------------
# CORD category → NER entity mapping
# ---------------------------------------------------------------------------
# WHY THIS IS AN EXACT-MATCH DICT AND NOT A SUBSTRING CASCADE:
#
# The previous implementation tested substrings in priority order, ending with
# `if "price" in c: return "TOTAL_PRICE"`. That single line collapsed
#     menu.price, sub_total.subtotal_price, sub_total.tax_price,
#     total.total_price, total.cashprice, total.changeprice
# into ONE tag. Line items and summary rows therefore carried identical labels
# in the training data, so no model trained on it could ever separate them —
# which is the upstream cause of the "50,000 receipt reported as 145,455" bug.
# The cascade also routed `void_menu.nm` to PRODUCT_NAME via its ".nm" test,
# teaching the model that voided items are ordinary products.
#
# Exact keys on the full dotted category make every decision explicit and make
# an unrecognised field loud (see _CATEGORY_MAP_MISSES) instead of silently
# landing in whichever branch matched first.
#
# NOTE ON COVERAGE: CORD's ontology covers line items, sub-totals and totals —
# it has NO store-name or date fields. STORE_NAME and DATE therefore still come
# from the Kaggle CVAT annotations and, at inference time, from
# robust_inference._extract_header_heuristic.
_CORD_CATEGORY_MAP: Dict[str, str] = {
    # ---- line items ----
    # NOTE: CORD spells sub-item fields with a DOT ("menu.sub.nm"), not an
    # underscore. Verified against naver-clova-ix/cord-v2, which yields exactly
    # 29 distinct categories across its 1000 receipts.
    "menu.nm":               "PRODUCT_NAME",
    "menu.sub.nm":           "PRODUCT_NAME",
    "menu.cnt":              "QUANTITY",
    "menu.sub.cnt":          "QUANTITY",
    "menu.unitprice":        "UNIT_PRICE",
    "menu.sub.unitprice":    "UNIT_PRICE",
    "menu.price":            "ITEM_TOTAL",
    "menu.sub.price":        "ITEM_TOTAL",
    "menu.itemsubtotal":     "ITEM_TOTAL",
    # ---- receipt-level subtotal block ----
    "sub_total.subtotal_price": "SUBTOTAL",
    "sub_total.tax_price":      "TAX",
    "sub_total.service_price":  "SERVICE_CHARGE",
    "sub_total.othersvc_price": "SERVICE_CHARGE",
    # ---- receipt-level total block ----
    "total.total_price":      "GRAND_TOTAL",
    "total.cashprice":        "CASH",
    "total.creditcardprice":  "CASH",   # payment tendered, same role as cash
    "total.emoneyprice":      "CASH",
    "total.changeprice":      "CHANGE",
    # ---- header (not present in CORD; from Kaggle CVAT / other sources) ----
    "store_name": "STORE_NAME",
    "date":       "DATE",
}

# Categories deliberately mapped to O, listed explicitly so they are understood
# as decisions rather than oversights.
_CORD_CATEGORY_IGNORED: frozenset = frozenset({
    "void_menu.nm",            # voided items must NOT train as products
    "void_menu.price",
    "menu.discountprice",      # per-item discount, not the line total
    "menu.etc",
    "menu.num",                # item code / SKU, not a quantity
    "menu.vatyn",
    "sub_total.discount_price",
    "sub_total.etc",
    "total.menutype_cnt",      # count of distinct menu types, not item qty
    "total.menuqty_cnt",
    "total.total_etc",
})

# Every category string seen that matched neither table, for one-time reporting.
_CATEGORY_MAP_MISSES: "Counter[str]" = Counter()
_CATEGORY_MAP_HITS: "Counter[str]" = Counter()


def _map_category_to_entity(category: str) -> str:
    """Map a CORD/receipt field category to an NER entity name.

    Returns "O" for ignored or unrecognised categories. Unrecognised ones are
    tallied in _CATEGORY_MAP_MISSES; call report_category_mapping() after
    loading a dataset to see them.
    """
    c = (category or "").lower().strip()
    if not c:
        return "O"

    entity = _CORD_CATEGORY_MAP.get(c)
    if entity is not None:
        _CATEGORY_MAP_HITS[c] += 1
        return entity

    if c in _CORD_CATEGORY_IGNORED:
        _CATEGORY_MAP_HITS[c] += 1
        return "O"

    _CATEGORY_MAP_MISSES[c] += 1
    return "O"


def report_category_mapping() -> None:
    """Print how every observed category was mapped. Makes silent drops visible."""
    # ASCII only in printed output — Windows consoles default to cp1252 and
    # raise UnicodeEncodeError on arrows/emoji.
    print("\n[dataset_prep] Category -> entity mapping actually exercised:")
    for cat, n in sorted(_CATEGORY_MAP_HITS.items()):
        target = _CORD_CATEGORY_MAP.get(cat) or "O (ignored)"
        print(f"    {cat:28s} -> {target:16s} ({n} words)")
    if _CATEGORY_MAP_MISSES:
        print("\n[dataset_prep] WARNING - categories with NO mapping rule (all became O):")
        for cat, n in sorted(_CATEGORY_MAP_MISSES.items(), key=lambda kv: -kv[1]):
            print(f"    {cat:32s} -> O  ({n} words)  <-- add to _CORD_CATEGORY_MAP or _CORD_CATEGORY_IGNORED")
    else:
        print("[dataset_prep] All observed categories had an explicit rule.")
    print()


def _extract_tokens_from_valid_line(payload: Dict[str, Any], width: int, height: int) -> List[Dict[str, Any]]:
    valid_line = payload.get("valid_line")
    if not isinstance(valid_line, list):
        return []

    tokens: List[Dict[str, Any]] = []
    for line in valid_line:
        if not isinstance(line, dict):
            continue

        category = str(line.get("category", ""))
        entity = _map_category_to_entity(category)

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

            bbox = _quad_to_bbox(quad, width, height)
            if bbox is None:
                continue

            if entity == "O":
                label = "O"
            else:
                prefix = "B" if idx == 0 else "I"
                label = f"{prefix}-{entity}"

            tokens.append({"text": text, "bbox": bbox, "label": label})

    return tokens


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


def _token_bbox(token: Dict[str, Any], width: int, height: int) -> List[int] | None:
    raw = token.get("bbox") or token.get("box") or token.get("bounding_box")
    if raw is None and isinstance(token.get("points"), list):
        raw = token.get("points")

    if isinstance(raw, dict):
        x = float(raw.get("x", 0))
        y = float(raw.get("y", 0))
        w = float(raw.get("width", 0))
        h = float(raw.get("height", 0))
        return normalize_bbox([x, y, x + w, y + h], width, height)

    if not isinstance(raw, list):
        return None

    # Polygon of points [[x,y], ...]
    if raw and isinstance(raw[0], (list, tuple)):
        xs = [float(p[0]) for p in raw if len(p) >= 2]
        ys = [float(p[1]) for p in raw if len(p) >= 2]
        if not xs or not ys:
            return None
        return normalize_bbox([min(xs), min(ys), max(xs), max(ys)], width, height)

    # Flat [x0,y0,x1,y1]
    if len(raw) >= 4:
        try:
            return normalize_bbox([float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])], width, height)
        except (TypeError, ValueError):
            return None

    return None


def load_split(image_dir: str, json_dir: str) -> List[Dict[str, Any]]:
    image_path = Path(image_dir)
    json_path = Path(json_dir)

    if not image_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Split directories not found: {image_path} | {json_path}")

    examples: List[Dict[str, Any]] = []
    missing_images = 0
    empty_annotations = 0

    for json_file in sorted(json_path.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        image_file = _resolve_image_for_payload(image_path, json_file.stem, payload)
        if image_file is None:
            missing_images += 1
            continue

        image = _safe_open_image(image_file)
        width, height = image.size

        tokens_payload = _extract_tokens_from_valid_line(payload, width, height)
        if not tokens_payload:
            tokens_payload = _extract_tokens(payload)

        words: List[str] = []
        boxes: List[List[int]] = []
        labels: List[str] = []

        for token in tokens_payload:
            if not isinstance(token, dict):
                continue

            text = _token_text(token)
            bbox = _token_bbox(token, width, height)
            label = _token_label(token)

            if not text or bbox is None:
                continue

            words.append(text)
            boxes.append(bbox)
            labels.append(label)

        if not words:
            empty_annotations += 1
            continue

        examples.append(
            {
                "id": json_file.stem,
                "image_path": str(image_file),
                "tokens": words,
                "bboxes": boxes,
                "ner_tags": labels,
            }
        )

    split_name = Path(json_dir).parent.name or Path(json_dir).name
    print(
        f"[dataset_prep] {split_name}: loaded={len(examples)} "
        f"missing_images={missing_images} empty_annotations={empty_annotations}"
    )

    return examples


def build_dataset_dict(
    train_image_dir: str,
    train_json_dir: str,
    dev_image_dir: str,
    dev_json_dir: str,
    test_image_dir: str,
    test_json_dir: str,
) -> DatasetDict:
    return DatasetDict(
        {
            "train": Dataset.from_list(load_split(train_image_dir, train_json_dir)),
            "validation": Dataset.from_list(load_split(dev_image_dir, dev_json_dir)),
            "test": Dataset.from_list(load_split(test_image_dir, test_json_dir)),
        }
    )


def build_label_maps(dataset_dict: DatasetDict) -> Tuple[Dict[str, int], Dict[int, str]]:
    labels = set()
    for split_name in dataset_dict.keys():
        split = dataset_dict[split_name]
        if "ner_tags" not in split.column_names:
            continue
        for seq in split["ner_tags"]:
            labels.update(seq)

    labels.add("O")
    ordered = sorted(labels)
    label2id = {label: idx for idx, label in enumerate(ordered)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def prepare_for_layoutlm(
    dataset_dict: DatasetDict,
    label2id: Dict[str, int],
    processor_name: str = "microsoft/layoutlmv3-base",
    max_length: int = 512,
    map_batch_size: int = 2,
) -> Tuple[DatasetDict, LayoutLMv3Processor]:
    processor = LayoutLMv3Processor.from_pretrained(processor_name, apply_ocr=False)

    def encode_batch(examples: Dict[str, Any]) -> Dict[str, Any]:
        images = [_safe_open_image(Path(p)) for p in examples["image_path"]]
        encodings = processor(
            images=images,
            text=examples["tokens"],
            boxes=examples["bboxes"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

        batch_labels: List[List[int]] = []
        for batch_index in range(len(examples["tokens"])):
            word_ids = encodings.word_ids(batch_index=batch_index)
            word_labels = examples["ner_tags"][batch_index]

            encoded_labels: List[int] = []
            previous_word_idx = None
            for word_idx in word_ids:
                if word_idx is None:
                    encoded_labels.append(-100)
                elif word_idx != previous_word_idx:
                    raw_label = word_labels[word_idx] if word_idx < len(word_labels) else "O"
                    encoded_labels.append(label2id.get(raw_label, label2id["O"]))
                else:
                    encoded_labels.append(-100)
                previous_word_idx = word_idx

            batch_labels.append(encoded_labels)

        encodings["labels"] = batch_labels
        return dict(encodings)

    encoded = dataset_dict.map(
        encode_batch,
        batched=True,
        batch_size=map_batch_size,
        remove_columns=dataset_dict["train"].column_names,
        desc="Encoding receipts for LayoutLMv3",
    )
    return encoded, processor


# ---------------------------------------------------------------------------
# Kaggle CVAT receipt dataset integration
# ---------------------------------------------------------------------------

# Explicit mapping from CVAT label strings (lower-cased) to NER entity types.
# Only exact CVAT label names from annotations.xml are listed — no substring
# matching to avoid false positives on ambiguous label names.
_KAGGLE_CVAT_LABEL_MAP: Dict[str, str] = {
    "shop":      "STORE_NAME",
    "item":      "PRODUCT_NAME",
    "date_time": "DATE",
    "total":     "GRAND_TOTAL",
    # "receipt" is intentionally absent — polygon outlines map to O
}


def _map_kaggle_label_to_entity(cvat_label: str) -> str:
    """Maps a CVAT label string to an NER entity type name.

    Returns "O" for unrecognised labels (e.g. "receipt" polygon outlines).
    """
    return _KAGGLE_CVAT_LABEL_MAP.get(cvat_label.strip().lower(), "O")


def parse_kaggle_cvat_xml(
    annotations_xml_path: str,
    images_dir: str,
) -> List[Dict[str, Any]]:
    """Parse a CVAT v1.1 annotations.xml into LayoutLMv3-compatible samples.

    Each sample has the same schema as ``load_split()``:
        {
          "id":         str,
          "image_path": str,
          "tokens":     List[str],
          "bboxes":     List[List[int]],   # normalized 0-1000
          "ner_tags":   List[str],          # BIO labels
        }

    XML schema assumed (confirmed in Step 0):
        <annotations>
          <image id="..." name="0.jpg" width="..." height="...">
            <polygon label="receipt" .../>          ← skipped
            <box label="shop" xtl="..." ytl="..." xbr="..." ybr="...">
              <attribute name="text">WALMART</attribute>
            </box>
            ...
          </image>
        </annotations>

    A single <box> may contain a multi-word phrase (e.g. "GRAND TOTAL 5.11").
    The text is split on whitespace; the first sub-word gets a B- prefix and
    subsequent sub-words get I- prefixes so the BIO constraint is satisfied.

    All exceptions are caught per <image> element — one corrupt entry never
    aborts the full parse.
    """
    import xml.etree.ElementTree as ET

    xml_path   = Path(annotations_xml_path)
    images_path = Path(images_dir)

    if not xml_path.exists():
        print(f"[WARN] parse_kaggle_cvat_xml: annotations.xml not found at {xml_path}")
        return []

    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception as exc:
        print(f"[ERROR] parse_kaggle_cvat_xml: failed to parse XML: {exc}")
        return []

    examples: List[Dict[str, Any]] = []
    skipped = 0

    for image_elem in root:
        if image_elem.tag != "image":
            continue  # skip <meta>, <version> etc.

        try:
            img_name = image_elem.get("name", "")
            if not img_name:
                skipped += 1
                continue

            img_w = int(float(image_elem.get("width",  "1000") or "1000"))
            img_h = int(float(image_elem.get("height", "1000") or "1000"))
            if img_w <= 0:
                img_w = 1000
            if img_h <= 0:
                img_h = 1000

            # Resolve image file — try exact name first, then case-insensitive stem
            img_file = images_path / img_name
            if not img_file.exists():
                stem = Path(img_name).stem
                found = None
                for candidate in images_path.iterdir():
                    if candidate.is_file() and candidate.stem == stem:
                        found = candidate
                        break
                if found is None:
                    skipped += 1
                    continue
                img_file = found

            words:    List[str]       = []
            bboxes:   List[List[int]] = []
            ner_tags: List[str]       = []

            for box_elem in image_elem:
                if box_elem.tag != "box":
                    continue  # skip <polygon> and other non-box elements

                try:
                    raw_label = box_elem.get("label", "")
                    entity    = _map_kaggle_label_to_entity(raw_label)
                    if entity == "O":
                        continue  # skip receipt outlines and unmapped labels

                    # Extract text from <attribute name="text"> child
                    text_content = ""
                    for attr_elem in box_elem:
                        if (attr_elem.tag == "attribute"
                                and (attr_elem.get("name", "") or "").lower() == "text"):
                            text_content = (attr_elem.text or "").strip()
                            break

                    if not text_content:
                        continue

                    # Parse CVAT bounding box coordinates
                    xtl = float(box_elem.get("xtl", "0") or "0")
                    ytl = float(box_elem.get("ytl", "0") or "0")
                    xbr = float(box_elem.get("xbr", "0") or "0")
                    ybr = float(box_elem.get("ybr", "0") or "0")

                    norm_box = normalize_bbox([xtl, ytl, xbr, ybr], img_w, img_h)

                    # Split multi-word text; assign BIO prefixes
                    sub_words = text_content.split()
                    if not sub_words:
                        continue

                    for word_idx, word in enumerate(sub_words):
                        prefix = "B" if word_idx == 0 else "I"
                        words.append(word)
                        bboxes.append(norm_box)
                        ner_tags.append(f"{prefix}-{entity}")

                except Exception as box_exc:
                    print(f"[WARN] parse_kaggle_cvat_xml: skipping box in {img_name}: {box_exc}")
                    continue

            if not words:
                skipped += 1
                continue

            examples.append({
                "id":         Path(img_name).stem,
                "image_path": str(img_file),
                "tokens":     words,
                "bboxes":     bboxes,
                "ner_tags":   ner_tags,
            })

        except Exception as img_exc:
            print(f"[WARN] parse_kaggle_cvat_xml: skipping image element: {img_exc}")
            skipped += 1
            continue

    print(
        f"[dataset_prep] Kaggle CVAT: parsed={len(examples)} samples, "
        f"skipped={skipped} (missing image or no annotations)"
    )
    return examples


def build_kaggle_dataset(base_dir: str) -> "Dataset":
    """Build a HuggingFace Dataset from the Kaggle CVAT receipt dataset.

    Args:
        base_dir: Root directory containing ``images/`` and ``annotations.xml``.

    Returns:
        ``Dataset`` with columns identical to ``load_split()`` output so it can
        be merged with the original dataset via ``datasets.concatenate_datasets()``.
    """
    base_path      = Path(base_dir)
    annotations_xml = str(base_path / "annotations.xml")
    images_dir      = str(base_path / "images")

    examples = parse_kaggle_cvat_xml(annotations_xml, images_dir)
    if not examples:
        print("[WARN] build_kaggle_dataset: no examples parsed — returning empty Dataset.")
    return Dataset.from_list(examples)


# ---------------------------------------------------------------------------
# CORD dataset integration (naver-clova-ix/cord-v2)
# ---------------------------------------------------------------------------
# CORD — Consolidated Receipt Dataset for Post-OCR Parsing (Park et al.,
# NeurIPS 2019 Document Intelligence Workshop).
#
# HF schema (verified at load time by _cord_assert_schema, not assumed):
#   image:        PIL.Image
#   ground_truth: str  — JSON with keys gt_parse / meta / valid_line / roi
#
# valid_line[i] = {"words": [{"quad": {x1..y4}, "text": str, ...}],
#                  "category": "menu.nm" | "total.total_price" | ...,
#                  "group_id": int}
#
# This is the SAME structure _extract_tokens_from_valid_line already parses for
# the local-directory path, so conversion reuses it rather than duplicating the
# quad→bbox and BIO-tagging logic.

CORD_DATASET_ID = "naver-clova-ix/cord-v2"

# HF split name → the split name this repo's DatasetDict uses.
_CORD_SPLIT_ALIASES = {
    "train": "train",
    "validation": "validation",
    "dev": "validation",
    "test": "test",
}


def _cord_assert_schema(hf_split, split_name: str) -> None:
    """Fail loudly if the mirror's schema is not what the converter expects."""
    cols = hf_split.column_names
    missing = [c for c in ("image", "ground_truth") if c not in cols]
    if missing:
        raise ValueError(
            f"CORD split '{split_name}' is missing column(s) {missing}. "
            f"Found columns: {cols}. The mirror's layout has changed — inspect "
            f"it before trusting the conversion."
        )
    probe = json.loads(hf_split[0]["ground_truth"])
    if "valid_line" not in probe:
        raise ValueError(
            f"CORD split '{split_name}': ground_truth has keys {list(probe.keys())} "
            f"but no 'valid_line'. Word-level OCR + category data is required."
        )


def build_cord_dataset(
    cache_dir: str = "./.cord_cache",
    dataset_id: str = CORD_DATASET_ID,
    max_samples_per_split: Optional[int] = None,
) -> DatasetDict:
    """Load CORD and convert it to this repo's internal example contract.

    Each produced example matches ``load_split()`` output exactly::

        {"id": str, "image_path": str,
         "tokens": List[str],
         "bboxes": List[[x0, y0, x1, y1]],   # normalized 0-1000
         "ner_tags": List[str]}              # IOB2: first word of a field B-,
                                             # continuations I-, else O

    CORD's official train/validation/test split is preserved — it is NOT
    re-split here, so results stay comparable with published CORD numbers.

    Images are materialised to ``cache_dir`` because the rest of this pipeline
    (``prepare_for_layoutlm*``) opens images by path, while HF yields in-memory
    PIL objects. Existing files are reused, so reruns are cheap.

    Args:
        max_samples_per_split: Cap per split, for smoke tests. None = all.
    """
    from datasets import load_dataset

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    print(f"[dataset_prep] Loading CORD from '{dataset_id}' ...")
    raw = load_dataset(dataset_id)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    for hf_split_name in raw.keys():
        hf_split_name = str(hf_split_name)  # DatasetDict keys are plain strings; str() satisfies str|NamedSplit
        target = _CORD_SPLIT_ALIASES.get(hf_split_name)
        if target is None:
            print(f"[dataset_prep] CORD: ignoring unrecognised split '{hf_split_name}'")
            continue

        hf_split = raw[hf_split_name]
        _cord_assert_schema(hf_split, hf_split_name)

        split_dir = cache_root / target
        split_dir.mkdir(parents=True, exist_ok=True)

        n = len(hf_split)
        if max_samples_per_split is not None:
            n = min(n, max_samples_per_split)

        kept = 0
        skipped_no_tokens = 0
        for idx in range(n):
            try:
                example = hf_split[idx]
                image = example["image"]
                if image.mode != "RGB":
                    image = image.convert("RGB")
                width, height = image.size

                image_path = split_dir / f"{target}_{idx:05d}.png"
                if not image_path.exists():
                    image.save(image_path, format="PNG")

                payload = json.loads(example["ground_truth"])
                tokens_payload = _extract_tokens_from_valid_line(payload, width, height)

                words:   List[str]       = []
                boxes:   List[List[int]] = []
                labels:  List[str]       = []
                for token in tokens_payload:
                    text = token.get("text", "")
                    bbox = token.get("bbox")
                    if not text or bbox is None:
                        continue
                    words.append(text)
                    boxes.append(bbox)
                    labels.append(token.get("label", "O"))

                if not words:
                    skipped_no_tokens += 1
                    continue

                splits[target].append({
                    "id":         f"cord_{target}_{idx:05d}",
                    "image_path": str(image_path),
                    "tokens":     words,
                    "bboxes":     boxes,
                    "ner_tags":   labels,
                })
                kept += 1

            except Exception as exc:
                print(f"[WARN] CORD {hf_split_name}[{idx}] skipped: {exc}")
                continue

        print(f"[dataset_prep] CORD {hf_split_name} -> {target}: "
              f"kept={kept} skipped_no_tokens={skipped_no_tokens}")

    return DatasetDict({
        name: Dataset.from_list(rows) for name, rows in splits.items()
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare receipt dataset for LayoutLMv3 token classification")
    parser.add_argument("--train-image-dir", required=True)
    parser.add_argument("--train-json-dir", required=True)
    parser.add_argument("--dev-image-dir", required=True)
    parser.add_argument("--dev-json-dir", required=True)
    parser.add_argument("--test-image-dir", required=True)
    parser.add_argument("--test-json-dir", required=True)
    parser.add_argument("--output-dir", default="./layoutlm_dataset")
    parser.add_argument("--model-name", default="microsoft/layoutlmv3-base")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--map-batch-size", type=int, default=2)
    args = parser.parse_args()

    dataset_dict = build_dataset_dict(
        args.train_image_dir,
        args.train_json_dir,
        args.dev_image_dir,
        args.dev_json_dir,
        args.test_image_dir,
        args.test_json_dir,
    )

    label2id, id2label = build_label_maps(dataset_dict)
    encoded_dataset, processor = prepare_for_layoutlm(
        dataset_dict=dataset_dict,
        label2id=label2id,
        processor_name=args.model_name,
        max_length=args.max_length,
        map_batch_size=args.map_batch_size,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoded_dataset.save_to_disk(str(out_dir / "encoded"))

    with open(out_dir / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=True, indent=2)
    with open(out_dir / "id2label.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=True, indent=2)

    processor.save_pretrained(str(out_dir / "processor"))
    print(f"Saved encoded dataset and metadata to: {out_dir}")


if __name__ == "__main__":
    main()
