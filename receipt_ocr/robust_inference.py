from __future__ import annotations

"""
robust_inference.py — EasyOCR → LayoutLMv3 receipt inference pipeline.

Bug-fix changelog (v2):
  1. STRICT FLOAT PARSING: _sanitize_price now rejects concatenated junk.
     If a cluster finds multiple price tokens, they are evaluated individually
     (largest → item_total, smallest → unit_price). No string gluing.
  2. Y-AXIS CUTOFF: Spatial clustering now enforces a hard Y-distance limit.
     Tokens whose Y-center is far below the product anchor are rejected as
     footer data (Grand Total, Cash, Change).
  3. HEADER EXTRACTION: store_name and date are extracted via heuristics from
     the top 30% of the receipt image, since the 9-label LayoutLMv3 model was
     never trained on STORE_NAME or DATE entities.
  4. OCR PREPROCESSING: cv2 grayscale → adaptive threshold → morphological
     dilation is applied before EasyOCR to improve recognition of thermal
     printer fonts and low-contrast camera captures.
"""

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import easyocr
import numpy as np
import torch
from PIL import Image, ImageFile
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ---------------------------------------------------------------------------
# Logging setup — verbose by default so clustering decisions are visible
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="[%(levelname)s] %(message)s",
)
log = logging.getLogger("robust_inference")


# ---------------------------------------------------------------------------
# Canonical entity constants & aliases
# ---------------------------------------------------------------------------
CANONICAL_PRODUCT = "PRODUCT"
CANONICAL_QTY = "QUANTITY"
CANONICAL_UNIT = "UNIT_PRICE"
CANONICAL_TOTAL = "ITEM_TOTAL"

ENTITY_ALIASES = {
    "PRODUCT": CANONICAL_PRODUCT,
    "PRODUCT_NAME": CANONICAL_PRODUCT,
    "ITEM": CANONICAL_PRODUCT,
    "ITEM_NAME": CANONICAL_PRODUCT,
    "QTY": CANONICAL_QTY,
    "QUANTITY": CANONICAL_QTY,
    "UNIT_PRICE": CANONICAL_UNIT,
    "PRICE": CANONICAL_UNIT,
    "UNITPRICE": CANONICAL_UNIT,
    "TOTAL_PRICE": CANONICAL_TOTAL,
    "ITEM_TOTAL": CANONICAL_TOTAL,
    "LINE_TOTAL": CANONICAL_TOTAL,
    # New entities introduced by Kaggle CVAT training data
    "STORE_NAME": "STORE_NAME",
    "DATE": "DATE",
    "GRAND_TOTAL": "GRAND_TOTAL",
}


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
def _resolve_image_path(image_path: str) -> Path:
    requested = Path(image_path)
    if requested.exists() and requested.is_file():
        return requested

    filename = requested.name
    search_dirs = [
        Path.cwd(),
        Path.cwd() / "images",
        Path.cwd() / "dataset" / "test" / "image",
        Path.cwd() / "dataset" / "dev" / "image",
        Path.cwd() / "dataset" / "train" / "image",
    ]

    for base_dir in search_dirs:
        candidate = base_dir / filename
        if candidate.exists() and candidate.is_file():
            log.info("Image not found at provided path, using: %s", candidate)
            return candidate

    raise FileNotFoundError(
        f"Image file not found: {image_path}. "
        "Provide a valid absolute path or place the file in dataset/test/image and pass the filename."
    )


# ---------------------------------------------------------------------------
# Bbox utilities
# ---------------------------------------------------------------------------
def normalize_bbox(bbox: List[float], width: int, height: int) -> List[int]:
    x0, y0, x1, y1 = bbox
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]

    x0 = int(max(0, min(1000, round(1000 * (x0 / width)))))
    y0 = int(max(0, min(1000, round(1000 * (y0 / height)))))
    x1 = int(max(0, min(1000, round(1000 * (x1 / width)))))
    y1 = int(max(0, min(1000, round(1000 * (y1 / height)))))

    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def _bbox_from_easyocr_polygon(bbox: Any) -> List[float]:
    if not isinstance(bbox, list) or not bbox:
        return [0.0, 0.0, 0.0, 0.0]

    points = [pt for pt in bbox if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    if not points:
        return [0.0, 0.0, 0.0, 0.0]

    xs = [float(pt[0]) for pt in points]
    ys = [float(pt[1]) for pt in points]
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def _label_parts(label: str) -> Tuple[str, str]:
    if not label:
        return "", "O"
    if "-" in label:
        prefix, entity = label.split("-", 1)
        return prefix.upper(), entity.upper()
    return "B", label.upper()


def _canonical_entity(entity: str) -> str:
    key = (entity or "").upper().strip()
    return ENTITY_ALIASES.get(key, key)


def _bbox_center(box: List[int]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _bbox_union(boxes: List[List[int]]) -> List[int]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return [x0, y0, x1, y1]


def _euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------------------
# BUG FIX #1: Strict numeric parsing
# ---------------------------------------------------------------------------
def _strict_parse_float(text: str) -> Optional[float]:
    """Parse a SINGLE numeric value from text. Returns None if the text does
    not clearly represent one number.

    This is the core fix for the concatenation bug: we refuse to glue multiple
    digit sequences together. We only accept text that, after stripping
    currency symbols and whitespace, looks like ONE number.
    """
    if not text:
        return None

    cleaned = text.strip()
    # Strip currency symbols / prefixes
    cleaned = re.sub(r"[@$€¥£₹]", "", cleaned)
    cleaned = re.sub(r"\b(USD|IDR|RP|Rp)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()

    if not cleaned:
        return None

    # --- Handle thousand separators ---
    # Indonesian: "11.000" or "1.500.000" (dots as thousands separators)
    # Also: "11,000" (commas as thousands separators)

    if "," in cleaned and "." in cleaned:
        # Both present: determine which is decimal vs thousands
        if cleaned.rfind(",") > cleaned.rfind("."):
            # Comma is the decimal separator (European): "1.500,00"
            cleaned = cleaned.replace(".", "")
            cleaned = cleaned.replace(",", ".")
        else:
            # Dot is the decimal separator (US): "1,500.00"
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in {1, 2}:
            # Likely decimal: "38,50"
            cleaned = cleaned.replace(",", ".")
        else:
            # Thousands separator: "11,000" or "1,500,000"
            cleaned = cleaned.replace(",", "")
    elif "." in cleaned:
        parts = cleaned.split(".")
        # Indonesian convention: "20.000" → 20000
        if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]):
            cleaned = "".join(parts)
        elif len(parts) > 2:
            # Multiple dots with irregular grouping → strip all
            cleaned = "".join(parts)
        # else: single dot with non-3-digit fraction → treat as decimal point

    # Final validation: must look like a single number
    cleaned = cleaned.strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        log.debug("  _strict_parse_float REJECTED '%s' → cleaned='%s' (not a single number)", text, cleaned)
        return None

    try:
        value = float(cleaned)
    except ValueError:
        return None

    # Sanity: receipt prices should not be astronomically large
    if value > 1e9:
        log.warning("  _strict_parse_float REJECTED '%s' → %.2f (exceeds 1 billion, likely concatenation artifact)", text, value)
        return None

    log.debug("  _strict_parse_float '%s' → %.2f", text, value)
    return value


def _sanitize_qty(text: str) -> int | float | None:
    if not text:
        return None

    cleaned = text.strip().upper()
    cleaned = re.sub(r"\b(PCS?|PC|QTY|EACH|EA)\b", " ", cleaned)
    cleaned = cleaned.replace("X", " ")
    match = re.search(r"\d+(?:\.\d+)?", cleaned)
    if not match:
        return None

    try:
        value = float(match.group(0))
    except ValueError:
        return None

    if abs(value - round(value)) < 1e-8:
        return int(round(value))
    return value


def _sanitize_price(text: str) -> float | None:
    """Sanitize a price string into a float.

    BUG FIX #1: This now delegates to _strict_parse_float which refuses
    to concatenate multiple digit sequences.
    """
    return _strict_parse_float(text)


# ---------------------------------------------------------------------------
# BUG FIX #3: Heuristic header extraction (store name & date)
# ---------------------------------------------------------------------------
# Common date patterns on Indonesian / international receipts
_DATE_PATTERNS = [
    # dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy
    re.compile(r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b"),
    # yyyy/mm/dd, yyyy-mm-dd
    re.compile(r"\b(\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})\b"),
    # "10 Jan 2025", "10 January 2025"
    re.compile(
        r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
        re.IGNORECASE,
    ),
    # "Jan 10, 2025" / "August 9, 2025"
    re.compile(
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
        re.IGNORECASE,
    ),
    # "August 9th, 2025" / "Aug 9th 2025"  (ordinal suffix)
    re.compile(
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{2,4})\b",
        re.IGNORECASE,
    ),
    # "9th, August 2025" / "9th August 2025"
    re.compile(
        r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*,?\s*\d{2,4})\b",
        re.IGNORECASE,
    ),
]

# Words that are clearly NOT store names (footer / receipt keywords)
_SKIP_WORDS = {
    "total", "subtotal", "sub_total", "cash", "change", "changed", "tax",
    "discount", "qty", "quantity", "price", "item", "items", "receipt",
    "thank", "thanks", "terima", "kasih", "terimakasih", "no", "telp",
    "npwp", "fax", "email", "website", "www", "http", "https",
}

# ---------------------------------------------------------------------------
# Spatial fallback helpers (used when model produces no PRODUCT_NAME labels)
# ---------------------------------------------------------------------------
# Matches a standalone price token like "$45.00", "45.00", "38,00", "16,000", "1.500.000"
_PRICE_PATTERN = re.compile(
    r"^\$?"
    r"(?:\d{1,3}(?:[,.]\d{3})+(?:[.,]\d{1,2})?"  # thousands: 16,000 / 1.500.000 / 16,000.50
    r"|\d{1,6}(?:[.,]\d{1,2})?)"                   # simple: 16.50 / 16000 / 16,50
    r"$"
)

# Row-level words that indicate the row is NOT a product line
_SKIP_ROW_WORDS: frozenset = frozenset({
    "subtotal", "sub_total", "tax", "tip", "cash", "change",
    "credit", "card", "discount", "balance", "service",
    "gratuity", "void", "refund", "receipt",
})

# Keywords whose row contains the grand total amount
_TOTAL_KEYWORDS: frozenset = frozenset({"total", "amount due", "total due", "grand total"})


def _group_words_into_rows(
    words: List[str],
    boxes: List[List[int]],
    y_tolerance: int = 28,
) -> List[List[Tuple[str, List[int]]]]:
    """Group (word, box) pairs into horizontal rows by Y-center proximity."""
    if not words:
        return []
    paired = sorted(zip(words, boxes), key=lambda p: (p[1][1] + p[1][3]) / 2.0)
    rows: List[List[Tuple[str, List[int]]]] = []
    cur_row: List[Tuple[str, List[int]]] = [paired[0]]  # type: ignore[assignment]
    cur_y = (paired[0][1][1] + paired[0][1][3]) / 2.0
    for word, box in paired[1:]:
        y = (box[1] + box[3]) / 2.0
        if abs(y - cur_y) <= y_tolerance:
            cur_row.append((word, box))  # type: ignore[arg-type]
            cur_y = sum((b[1] + b[3]) / 2.0 for _, b in cur_row) / len(cur_row)
        else:
            rows.append(sorted(cur_row, key=lambda p: p[1][0]))
            cur_row = [(word, box)]  # type: ignore[assignment]
            cur_y = y
    rows.append(sorted(cur_row, key=lambda p: p[1][0]))
    return rows


def _extract_line_items_spatial(
    words: List[str],
    boxes: List[List[int]],
) -> List[Dict[str, Any]]:
    """Spatial fallback: extract line items without relying on model labels.

    Works for the common right-aligned price layout: product names on the left,
    prices right-aligned.  Called when the model produces no PRODUCT_NAME spans.
    """
    rows = _group_words_into_rows(words, boxes)
    line_items: List[Dict[str, Any]] = []

    for row in rows:
        # Find price tokens in this row
        price_tokens = [
            (w, b) for w, b in row
            if _PRICE_PATTERN.match(w.replace(" ", "").strip())
        ]
        if not price_tokens:
            continue

        # Use the rightmost price as the line total
        price_token = max(price_tokens, key=lambda p: (p[1][0] + p[1][2]) / 2.0)
        price_val = _strict_parse_float(
            price_token[0].replace("$", "").replace(",", ".").strip()
        )
        if price_val is None or price_val <= 0:
            continue

        # Words to the left of the price token form the product name
        price_left_x = price_token[1][0]
        name_parts = [
            w for w, b in row
            if b[2] < price_left_x + 50
            and not _PRICE_PATTERN.match(w.replace(" ", "").strip())
        ]
        product_name = " ".join(name_parts).strip()
        if not product_name:
            continue

        # Skip footer / summary rows
        words_lower = frozenset(re.findall(r"[a-z]+", product_name.lower()))
        if words_lower & _SKIP_ROW_WORDS:
            continue
        # Skip purely numeric / time rows
        if re.fullmatch(r"[\d\s:.,\-/()\ xX%_]+", product_name):
            continue

        line_items.append({
            "product_name": product_name,
            "quantity": 1,
            "unit_price": price_val,
            "item_total": price_val,
        })
        log.info("[spatial] '%s' → item_total=%.2f", product_name, price_val)

    return line_items


def _extract_grand_total_heuristic(
    words: List[str],
    boxes: List[List[int]],
) -> Optional[float]:
    """Scan rows bottom-up for a TOTAL keyword line and return its price value."""
    rows = _group_words_into_rows(words, boxes)
    for row in reversed(rows):
        row_text = " ".join(w.lower().strip(".,") for w, _ in row)
        # Skip subtotal / tax / tip lines
        if any(skip in row_text for skip in ("subtotal", "sub_total", "tax", "tip", "credit")):
            continue
        if any(kw in row_text for kw in _TOTAL_KEYWORDS):
            for w, _ in reversed(row):
                clean = w.replace("$", "").replace(",", ".").strip()
                val = _strict_parse_float(clean)
                if val is not None and val > 0:
                    log.info("[grand_total_heuristic] Found grand total: %.2f (row: '%s')", val, row_text)
                    return val
    return None


def _extract_header_heuristic(
    words: List[str],
    boxes: List[List[int]],
) -> Tuple[str, str]:
    """Extract store_name and date from OCR words in the top 30% of the receipt.

    Since the LayoutLMv3 model was NOT trained on STORE_NAME or DATE entities,
    we use spatial + regex heuristics on the raw EasyOCR output.
    """
    if not words:
        return "", ""

    # Only consider words in the top 30% of the normalized 0-1000 coordinate space
    TOP_CUTOFF = 300

    top_words: List[Tuple[str, List[int]]] = []
    for word, box in zip(words, boxes):
        y_center = (box[1] + box[3]) / 2.0
        if y_center <= TOP_CUTOFF:
            top_words.append((word, box))

    log.info("=== HEADER EXTRACTION: %d words in top 30%% of receipt ===", len(top_words))
    for w, b in top_words:
        log.debug("  top_word: '%s'  bbox=%s  y_center=%.0f", w, b, (b[1] + b[3]) / 2.0)

    # --- Date extraction ---
    date_str = ""
    for word, _ in top_words:
        for pattern in _DATE_PATTERNS:
            m = pattern.search(word)
            if m:
                date_str = m.group(1).strip()
                log.info("  DATE found: '%s' (from word '%s')", date_str, word)
                break
        if date_str:
            break

    # If no date in individual words, try combining consecutive words
    if not date_str:
        combined_top = " ".join(w for w, _ in top_words)
        for pattern in _DATE_PATTERNS:
            m = pattern.search(combined_top)
            if m:
                date_str = m.group(1).strip()
                log.info("  DATE found (combined): '%s'", date_str)
                break

    # --- Store name extraction ---
    # Strategy: collect lines from the very top of the receipt.
    # Group words by Y-position into lines, take the first 1-3 lines that
    # look like a store name (not a date, not a number, not a skip-word).
    store_lines: List[str] = []

    # Sort top words by Y then X
    sorted_top = sorted(top_words, key=lambda t: ((t[1][1] + t[1][3]) / 2.0, t[1][0]))

    current_line_words: List[str] = []
    current_y: float = -999

    for word, box in sorted_top:
        y_center = (box[1] + box[3]) / 2.0
        # New line if Y jumps by more than ~30 normalized units
        if current_line_words and abs(y_center - current_y) > 30:
            line = " ".join(current_line_words).strip()
            if line:
                store_lines.append(line)
            current_line_words = []
        current_line_words.append(word)
        current_y = y_center

    if current_line_words:
        line = " ".join(current_line_words).strip()
        if line:
            store_lines.append(line)

    log.debug("  Header lines (top region): %s", store_lines)

    # Filter: pick lines that look like a store name
    store_name_parts: List[str] = []
    for line in store_lines[:4]:  # only check first 4 lines
        lower = line.lower().strip()

        # Skip if it's a date
        is_date = False
        for pattern in _DATE_PATTERNS:
            if pattern.search(line):
                is_date = True
                break
        if is_date:
            continue

        # Skip if it's purely numeric
        if re.fullmatch(r"[\d\s,.\-/]+", line):
            continue

        # Skip if it contains a time pattern (HH:MM) or AM/PM marker
        if re.search(r"\b\d{1,2}:\d{2}\b", line) or re.search(r"\b[AP]M\b", line, re.IGNORECASE):
            continue

        # Skip if contains skip words
        line_words_lower = set(re.findall(r"[a-z]+", lower))
        if line_words_lower & _SKIP_WORDS:
            continue

        # Skip very short single-char lines
        if len(line.strip()) < 2:
            continue

        store_name_parts.append(line.strip())

        # Take at most 2 lines for the store name
        if len(store_name_parts) >= 2:
            break

    store_name = " ".join(store_name_parts).strip()
    log.info("  STORE_NAME extracted: '%s'", store_name)
    log.info("  DATE extracted: '%s'", date_str)

    return store_name, date_str


def _extract_store_or_date(words: List[str], labels: List[str], entity_name: str) -> str:
    """Legacy model-based extraction. Kept for compatibility but now supplemented
    by _extract_header_heuristic for store_name and date.
    """
    # NOTE: The current model (9-label schema) does NOT have STORE_NAME or DATE
    # labels, so this will always return "". The actual extraction is done
    # by _extract_header_heuristic in build_receipt_json.
    chunks: List[str] = []
    current: List[str] = []

    for word, label in zip(words, labels):
        prefix, entity = _label_parts(label)
        if entity != entity_name:
            if current:
                chunks.append(" ".join(current).strip())
                current = []
            continue

        if prefix == "B" and current:
            chunks.append(" ".join(current).strip())
            current = [word]
        else:
            current.append(word)

    if current:
        chunks.append(" ".join(current).strip())

    return " ".join(chunks).strip()


# ---------------------------------------------------------------------------
# Product span building
# ---------------------------------------------------------------------------
def _build_product_spans(tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    product_tokens = [t for t in tokens if t["entity"] == CANONICAL_PRODUCT]
    product_tokens.sort(key=lambda t: (t["center"][1], t["center"][0]))

    spans: List[Dict[str, Any]] = []
    current: List[Dict[str, Any]] = []

    for token in product_tokens:
        if token["prefix"] == "B" or not current:
            if current:
                current.sort(key=lambda t: (t["center"][1], t["box"][0]))
                boxes = [t["box"] for t in current]
                spans.append(
                    {
                        "tokens": current,
                        "bbox": _bbox_union(boxes),
                        "center": _bbox_center(_bbox_union(boxes)),
                    }
                )
            current = [token]
            continue

        prev = current[-1]
        prev_h = max(1, prev["box"][3] - prev["box"][1])
        dy = abs(token["center"][1] - prev["center"][1])
        dx = token["box"][0] - prev["box"][2]

        if token["prefix"] == "I" and dy <= max(55, prev_h * 1.8) and dx <= 240:
            current.append(token)
        else:
            current.sort(key=lambda t: (t["center"][1], t["box"][0]))
            boxes = [t["box"] for t in current]
            spans.append(
                {
                    "tokens": current,
                    "bbox": _bbox_union(boxes),
                    "center": _bbox_center(_bbox_union(boxes)),
                }
            )
            current = [token]

    if current:
        current.sort(key=lambda t: (t["center"][1], t["box"][0]))
        boxes = [t["box"] for t in current]
        spans.append(
            {
                "tokens": current,
                "bbox": _bbox_union(boxes),
                "center": _bbox_center(_bbox_union(boxes)),
            }
        )

    return spans


# ---------------------------------------------------------------------------
# Value span merging (B+I tokens → text spans)
# ---------------------------------------------------------------------------
def _merge_value_spans(token_list: List[Dict[str, Any]]) -> List[str]:
    """Group consecutive B+I tokens into text spans.

    E.g., B-QUANTITY "8" + I-QUANTITY "PCS" → ["8 PCS"]
         B-UNIT_PRICE "@20" + I-UNIT_PRICE ".000" → ["@20 .000"]
    """
    if not token_list:
        return []
    sorted_tokens = sorted(token_list, key=lambda t: (t["center"][1], t["box"][0]))
    spans: List[str] = []
    current_parts: List[str] = []
    for token in sorted_tokens:
        if token["prefix"] == "B" and current_parts:
            spans.append(" ".join(current_parts))
            current_parts = [token["word"]]
        else:
            current_parts.append(token["word"])
    if current_parts:
        spans.append(" ".join(current_parts))
    return spans


# ---------------------------------------------------------------------------
# BUG FIX #1 continued: Individual token price extraction
# ---------------------------------------------------------------------------
def _extract_prices_from_tokens(token_list: List[Dict[str, Any]]) -> List[float]:
    """Extract price values by parsing EACH token individually first,
    then falling back to merged B+I spans only if individual parsing fails.

    This prevents the concatenation bug where "11000" + "11000" became
    "1100011000.0".
    """
    prices: List[float] = []

    # Strategy 1: Try each token's text individually
    for token in sorted(token_list, key=lambda t: (t["center"][1], t["box"][0])):
        word = token["word"]
        val = _strict_parse_float(word)
        if val is not None and val > 0:
            prices.append(val)
            log.debug("    Individual token price: '%s' → %.2f", word, val)

    # Strategy 2: If no individual tokens parsed, try merged spans
    # (handles cases like "@20" + ".000" → "@20 .000" → 20000)
    if not prices:
        for span_text in _merge_value_spans(token_list):
            val = _strict_parse_float(span_text)
            if val is not None and val > 0:
                prices.append(val)
                log.debug("    Merged span price: '%s' → %.2f", span_text, val)

    return prices


# ---------------------------------------------------------------------------
# BUG FIX #2: Y-axis aware spatial clustering
# ---------------------------------------------------------------------------

# Maximum Y-distance (in normalized 0-1000 coords) between a product anchor
# and a value token. Anything beyond this is footer data.
MAX_Y_DISTANCE_FROM_ANCHOR = 80  # ~8% of the receipt height


def cluster_receipt_items(words: List[str], boxes: List[List[int]], labels: List[str]) -> List[Dict[str, Any]]:
    """
    Graph-style spatial clustering for receipt line items.

    Anchor: B-PRODUCT / B-PRODUCT_NAME tokens.
    For each anchor span, nearby QUANTITY, UNIT_PRICE, ITEM_TOTAL tokens are attached
    via a dynamic spatial window + Euclidean nearest-anchor assignment.

    BUG FIX #2: Hard Y-axis cutoff prevents footer data from being attached.
    """
    if not (len(words) == len(boxes) == len(labels)):
        return []

    tokens: List[Dict[str, Any]] = []
    for idx, (word, box, label) in enumerate(zip(words, boxes, labels)):
        if not box or len(box) < 4:
            continue

        prefix, raw_entity = _label_parts(label)
        entity = _canonical_entity(raw_entity)

        token_box = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
        token_center = _bbox_center(token_box)

        tokens.append(
            {
                "idx": idx,
                "word": (word or "").strip(),
                "box": token_box,
                "center": token_center,
                "prefix": prefix,
                "entity": entity,
            }
        )

    if not tokens:
        return []

    anchors = _build_product_spans(tokens)
    if not anchors:
        return []

    log.info("=" * 70)
    log.info("CLUSTERING: Found %d product anchors", len(anchors))
    for i, a in enumerate(anchors):
        name = " ".join(t["word"] for t in a["tokens"])
        log.info("  Anchor[%d]: '%s'  bbox=%s  center=(%.0f, %.0f)", i, name, a["bbox"], a["center"][0], a["center"][1])

    value_tokens = [
        t
        for t in tokens
        if t["entity"] in {CANONICAL_QTY, CANONICAL_UNIT, CANONICAL_TOTAL}
    ]

    log.info("  Value tokens to assign: %d", len(value_tokens))
    for vt in value_tokens:
        log.debug("    value_token: '%s' entity=%s  center=(%.0f, %.0f)", vt["word"], vt["entity"], vt["center"][0], vt["center"][1])

    clusters: Dict[int, Dict[str, Any]] = {}
    for anchor_idx, anchor in enumerate(anchors):
        clusters[anchor_idx] = {
            "product_tokens": anchor["tokens"],
            CANONICAL_QTY: [],
            CANONICAL_UNIT: [],
            CANONICAL_TOTAL: [],
        }

    for value_token in value_tokens:
        best_anchor_idx: int | None = None
        best_score = float("inf")

        vt_cx, vt_cy = value_token["center"]

        for anchor_idx, anchor in enumerate(anchors):
            ax0, ay0, ax1, ay1 = anchor["bbox"]
            aw = max(1, ax1 - ax0)
            ah = max(1, ay1 - ay0)
            a_cy = anchor["center"][1]

            # --- BUG FIX #2: Hard Y-axis cutoff ---
            # If the value token is significantly BELOW the anchor, reject it.
            y_distance = vt_cy - a_cy
            if y_distance > MAX_Y_DISTANCE_FROM_ANCHOR:
                log.debug(
                    "    REJECTED '%s' for anchor[%d] '%s': Y-distance=%.0f > max=%d (footer data)",
                    value_token["word"],
                    anchor_idx,
                    " ".join(t["word"] for t in anchor["tokens"]),
                    y_distance,
                    MAX_Y_DISTANCE_FROM_ANCHOR,
                )
                continue

            # Also reject if the token is too far ABOVE the anchor
            if y_distance < -MAX_Y_DISTANCE_FROM_ANCHOR:
                log.debug(
                    "    REJECTED '%s' for anchor[%d]: Y-distance=%.0f (too far above)",
                    value_token["word"],
                    anchor_idx,
                    y_distance,
                )
                continue

            # X-axis spatial window (generous for prices on the right side)
            left = ax0 - max(40, int(0.25 * aw))
            right = ax1 + max(220, int(2.8 * aw))

            if not (left <= vt_cx <= right):
                log.debug(
                    "    REJECTED '%s' for anchor[%d]: X=%.0f outside [%d, %d]",
                    value_token["word"],
                    anchor_idx,
                    vt_cx,
                    left,
                    right,
                )
                continue

            dist = _euclidean(anchor["center"], value_token["center"])
            radius = max(1.0, math.hypot(right - left, 2 * MAX_Y_DISTANCE_FROM_ANCHOR))
            score = dist / radius

            # Slight penalty for tokens to the left of the product name
            if vt_cx < ax0:
                score += 0.15

            if score < best_score:
                best_score = score
                best_anchor_idx = anchor_idx

        if best_anchor_idx is not None and best_score <= 1.0:
            log.info(
                "  ASSIGNED '%s' (%s) → anchor[%d] '%s' (score=%.3f)",
                value_token["word"],
                value_token["entity"],
                best_anchor_idx,
                " ".join(t["word"] for t in anchors[best_anchor_idx]["tokens"]),
                best_score,
            )
            clusters[best_anchor_idx][value_token["entity"]].append(value_token)
        else:
            log.warning(
                "  ORPHANED '%s' (%s) — no anchor within threshold (best_score=%.3f, best_idx=%s)",
                value_token["word"],
                value_token["entity"],
                best_score if best_score != float("inf") else -1,
                best_anchor_idx,
            )

    # --- Build line items from clusters ---
    line_items: List[Dict[str, Any]] = []

    for anchor_idx, cluster in clusters.items():
        product_tokens = cluster["product_tokens"]
        product_tokens = sorted(product_tokens, key=lambda t: (t["center"][1], t["box"][0]))
        product_name = " ".join(t["word"] for t in product_tokens if t["word"]).strip()
        if not product_name:
            continue

        log.info("-" * 50)
        log.info("Building line item for: '%s'", product_name)

        # --- Quantity ---
        qty_values: List[int | float] = []
        for span_text in _merge_value_spans(cluster[CANONICAL_QTY]):
            value = _sanitize_qty(span_text)
            if value is not None:
                qty_values.append(value)
                log.debug("  qty span '%s' → %s", span_text, value)

        # --- BUG FIX #1: Extract prices individually, not from concatenated spans ---
        unit_values = _extract_prices_from_tokens(cluster[CANONICAL_UNIT])
        total_values = _extract_prices_from_tokens(cluster[CANONICAL_TOTAL])

        log.info("  Raw unit_values: %s", unit_values)
        log.info("  Raw total_values: %s", total_values)

        quantity: int | float = qty_values[0] if qty_values else 1
        unit_price: float | None = unit_values[0] if unit_values else None
        item_total: float | None = total_values[0] if total_values else None

        # --- BUG FIX #1: Smart price assignment ---
        # Collect ALL price values. If we have 2+, the smallest is unit_price
        # and the largest is item_total.
        all_price_values = sorted(set(
            [float(v) for v in unit_values + total_values if v is not None and v > 0]
        ))
        log.debug("  all_price_values (deduplicated & sorted): %s", all_price_values)

        if len(all_price_values) >= 2:
            # If unit_price > item_total, or either is missing, reassign
            candidate_unit = all_price_values[0]
            candidate_total = all_price_values[-1]

            if unit_price is None or item_total is None or unit_price > item_total:
                unit_price = candidate_unit
                item_total = candidate_total
                log.info("  Reassigned: unit_price=%.2f, item_total=%.2f (from sorted all_prices)", unit_price, item_total)
        elif len(all_price_values) == 1:
            # Only one price found — assign to whichever is missing
            single_price = all_price_values[0]
            if item_total is None and unit_price is None:
                # Ambiguous — assign to item_total (safer default)
                item_total = single_price
                log.debug("  Single price %.2f assigned to item_total", single_price)
            elif item_total is None:
                item_total = single_price
            elif unit_price is None:
                unit_price = single_price

        # Derive missing values
        if item_total is None and unit_price is not None:
            effective_qty = quantity if quantity else 1
            item_total = float(unit_price) * float(effective_qty)
            log.debug("  Derived item_total = %.2f * %s = %.2f", unit_price, effective_qty, item_total)

        if unit_price is None and item_total is not None and quantity:
            try:
                unit_price = float(item_total) / float(quantity)
                log.debug("  Derived unit_price = %.2f / %s = %.2f", item_total, quantity, unit_price)
            except ZeroDivisionError:
                unit_price = None

        final_unit = float(unit_price) if unit_price is not None else 0.0
        final_total = float(item_total) if item_total is not None else 0.0

        log.info(
            "  FINAL: product='%s' qty=%s unit=%.2f total=%.2f",
            product_name, quantity, final_unit, final_total,
        )

        line_items.append(
            {
                "product_name": product_name,
                "quantity": int(quantity) if isinstance(quantity, float) and quantity.is_integer() else quantity,
                "unit_price": final_unit,
                "item_total": final_total,
                "cluster_anchor_index": anchor_idx,
            }
        )

    return line_items


# ---------------------------------------------------------------------------
# JSON builder
# ---------------------------------------------------------------------------
def build_receipt_json(
    words: List[str],
    boxes: List[List[int]],
    labels: List[str],
) -> Dict[str, Any]:
    line_items = cluster_receipt_items(words, boxes, labels)

    # Spatial fallback: when the model produces no PRODUCT_NAME spans
    # (e.g. model over-predicts B-DATE), fall back to spatial row clustering.
    if not line_items:
        log.info("[build_receipt_json] Model gave no line items — using spatial fallback")
        line_items = _extract_line_items_spatial(words, boxes)

    # BUG FIX #3: Use heuristic header extraction instead of model-based
    # (model was never trained on STORE_NAME / DATE labels)
    store_name, date = _extract_header_heuristic(words, boxes)

    # Fallback: try model-based extraction in case the model is retrained someday
    if not store_name:
        store_name = _extract_store_or_date(words, labels, "STORE_NAME")
    if not date:
        model_date = _extract_store_or_date(words, labels, "DATE")
        # Only accept model-predicted date if it actually matches a known date pattern.
        # Without this guard the model mis-labels words like TOTAL/CASH as DATE and
        # those nonsense strings end up polluting the receipt JSON.
        if model_date and any(pat.search(model_date) for pat in _DATE_PATTERNS):
            date = model_date

    grand_total = round(sum(float(item.get("item_total", 0.0)) for item in line_items), 2)

    # Heuristic grand total fallback: when summing line items gives 0 (e.g. spatial
    # fallback includes tax/subtotal rows and model GRAND_TOTAL tokens are unusable).
    if grand_total == 0.0:
        heuristic_gt = _extract_grand_total_heuristic(words, boxes)
        if heuristic_gt is not None:
            grand_total = heuristic_gt

    for item in line_items:
        item.pop("cluster_anchor_index", None)

    # Prefer model-detected GRAND_TOTAL label when the model has been
    # retrained with the Kaggle data (which includes GRAND_TOTAL annotations).
    # Fall back to the summed value computed from line items.
    model_grand_total_tokens = [
        w for w, lbl in zip(words, labels)
        if _canonical_entity(_label_parts(lbl)[1]) == "GRAND_TOTAL"
    ]
    if model_grand_total_tokens:
        grand_total_str = " ".join(model_grand_total_tokens)
        parsed_gt = _strict_parse_float(grand_total_str)
        if parsed_gt is not None:
            grand_total = parsed_gt

    # Prefer model-detected STORE_NAME label over heuristic — only when the
    # model prediction is plausible (≤6 tokens, ≤60 chars, no price-like content).
    model_store_tokens = [
        w for w, lbl in zip(words, labels)
        if _canonical_entity(_label_parts(lbl)[1]) == "STORE_NAME"
    ]
    if model_store_tokens and len(model_store_tokens) <= 6:
        candidate = " ".join(model_store_tokens)
        # Reject if it looks like a date fragment or contains digits that look like prices
        _price_re = re.compile(r"\$|\d{1,3}[.,]\d{2}")
        if not _price_re.search(candidate) and len(candidate) <= 60:
            store_name = candidate

    # Prefer model-detected DATE label over heuristic — only when the
    # concatenated tokens actually match a recognisable date pattern.
    model_date_tokens = [
        w for w, lbl in zip(words, labels)
        if _canonical_entity(_label_parts(lbl)[1]) == "DATE"
    ]
    if model_date_tokens:
        candidate_date = " ".join(model_date_tokens)
        # Only accept if it matches one of the known date regex patterns
        _date_matched = any(pat.search(candidate_date) for pat in _DATE_PATTERNS)
        if _date_matched and len(model_date_tokens) <= 8:
            date = candidate_date

    return {
        # Legacy keys — kept for backward compatibility with existing API consumers
        "store_name": store_name,
        "date":       date,
        "line_items": line_items,
        "grand_total": float(grand_total),
        # New keys — added after Kaggle retraining
        "vendor":  store_name,
        "total":   str(grand_total),
    }


# ---------------------------------------------------------------------------
# Standalone helpers — reusable by external callers and KaggleReceiptDataset
# ---------------------------------------------------------------------------

def normalize_bbox_layoutlm(
    bbox_4pt: List[List[float]],
    image_width: int,
    image_height: int,
) -> List[int]:
    """Convert an EasyOCR 4-point polygon bbox to LayoutLMv3 normalised format.

    EasyOCR returns bboxes as [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].
    LayoutLMv3 expects [left, top, right, bottom] as integers in [0, 1000].

    Args:
        bbox_4pt:     4-element list of [x, y] points from EasyOCR.
        image_width:  Pixel width of the source image.
        image_height: Pixel height of the source image.

    Returns:
        [left, top, right, bottom] integers clamped to [0, 1000] with
        left < right and top < bottom guaranteed.
    """
    if image_width <= 0 or image_height <= 0:
        return [0, 0, 1, 1]

    xs = [float(pt[0]) for pt in bbox_4pt if len(pt) >= 2]
    ys = [float(pt[1]) for pt in bbox_4pt if len(pt) >= 2]
    if not xs or not ys:
        return [0, 0, 1, 1]

    x0, y0 = min(xs), min(ys)
    x1, y1 = max(xs), max(ys)

    left   = int(round((x0 / image_width)  * 1000))
    top    = int(round((y0 / image_height) * 1000))
    right  = int(round((x1 / image_width)  * 1000))
    bottom = int(round((y1 / image_height) * 1000))

    left   = max(0, min(left,   1000))
    top    = max(0, min(top,    1000))
    right  = max(left  + 1, min(right,  1000))
    bottom = max(top   + 1, min(bottom, 1000))

    return [left, top, right, bottom]


def run_easyocr_for_layoutlm(
    image_path: str,
    reader: "easyocr.Reader",
    min_confidence: float = 0.3,
) -> Optional[Dict[str, Any]]:
    """Run EasyOCR on an image and return words + normalised bboxes for LayoutLMv3.

    The ``reader`` argument must be a pre-initialised ``easyocr.Reader`` instance.
    Never create a Reader inside this function — model loading takes 10-30 seconds
    and will destroy DataLoader performance if called per-sample.

    Args:
        image_path:     Path to the receipt image file.
        reader:         A pre-initialised ``easyocr.Reader`` instance.
        min_confidence: Drop detections below this confidence threshold.

    Returns:
        Dict with keys ``words``, ``boxes``, ``image_width``, ``image_height``,
        ``raw_results``; or ``None`` on image-load / OCR failure.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img_w, img_h = img.size
    except Exception as exc:
        log.warning("run_easyocr_for_layoutlm: cannot open %s: %s", image_path, exc)
        return None

    try:
        results = reader.readtext(image_path, detail=1, paragraph=False)
    except Exception as exc:
        log.warning("run_easyocr_for_layoutlm: EasyOCR failed on %s: %s", image_path, exc)
        return None

    words: List[str]       = []
    boxes: List[List[int]] = []

    for item in results:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        bbox_4pt, text, conf = item[0], item[1], item[2]
        try:
            if float(conf) < min_confidence:
                continue
        except (TypeError, ValueError):
            continue

        # Split multi-word detections so each word gets its own slot
        sub_words = (text or "").strip().split()
        if not sub_words:
            continue

        norm_box = normalize_bbox_layoutlm(bbox_4pt, img_w, img_h)
        for word in sub_words:
            words.append(word)
            boxes.append(norm_box)

    return {
        "words":        words,
        "boxes":        boxes,
        "image_width":  img_w,
        "image_height": img_h,
        "raw_results":  results,
    }


# ---------------------------------------------------------------------------
# BUG FIX #4: OpenCV preprocessing for EasyOCR
# ---------------------------------------------------------------------------
def _preprocess_for_ocr(bgr_image: np.ndarray) -> np.ndarray:
    """Apply image preprocessing to improve EasyOCR accuracy on thermal
    receipt paper and low-contrast camera captures.

    Pipeline:
      1. Convert to grayscale
      2. Apply CLAHE (contrast-limited adaptive histogram equalization)
      3. Adaptive thresholding (Gaussian, inverted then re-inverted for white-bg)
      4. Slight morphological dilation to thicken thin strokes
    """
    log.info("=== OCR PREPROCESSING: Applying grayscale + CLAHE + adaptive threshold + dilation ===")

    # 1. Grayscale
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # 2. CLAHE for contrast normalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 3. Adaptive thresholding
    # Use Gaussian adaptive thresholding for better handling of uneven lighting
    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=11,
    )

    # 4. Slight morphological dilation to thicken thin thermal printer strokes
    # Use a small 2x2 kernel to avoid over-thickening
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    # Convert back to 3-channel for EasyOCR (it expects BGR/RGB)
    result = cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR)

    log.info("  Preprocessing complete: %s → %s", bgr_image.shape, result.shape)
    return result


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------
class RobustReceiptExtractor:
    def __init__(
        self,
        model_dir: str = "./smartbiz_layoutlmv3_model",
        easyocr_languages: List[str] | None = None,
        min_ocr_confidence: float = 0.2,
    ) -> None:
        if easyocr_languages is None:
            easyocr_languages = ["en"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir)
        getattr(self.model, "to")(self.device)
        self.model.eval()

        self.reader = easyocr.Reader(easyocr_languages, gpu=torch.cuda.is_available())
        self.min_ocr_confidence = min_ocr_confidence

        config_id2label = self.model.config.id2label or {}
        self.id2label = {int(k): v for k, v in config_id2label.items()}

        log.info("Model loaded from: %s", model_dir)
        log.info("Device: %s", self.device)
        log.info("Labels: %s", self.id2label)

    def _open_image(self, image_path: str) -> Image.Image:
        with Image.open(image_path) as img:
            return img.convert("RGB")

    def _run_easyocr(self, image_path: str) -> Tuple[List[str], List[List[float]]]:
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        # BUG FIX #4: Preprocess image before OCR
        preprocessed = _preprocess_for_ocr(bgr)

        # Run EasyOCR on both original and preprocessed, merge results
        # Strategy: prefer preprocessed for text clarity, but use original
        # as fallback for any regressions
        results_preprocessed = self.reader.readtext(preprocessed)
        results_original = self.reader.readtext(bgr)

        # Use whichever produces more high-confidence detections
        def _count_confident(results, threshold):
            return sum(1 for r in results if len(r) >= 3 and float(r[2]) >= threshold)

        n_pre = _count_confident(results_preprocessed, self.min_ocr_confidence)
        n_orig = _count_confident(results_original, self.min_ocr_confidence)

        if n_pre >= n_orig:
            results = results_preprocessed
            log.info("  Using PREPROCESSED OCR results (%d vs %d detections)", n_pre, n_orig)
        else:
            results = results_original
            log.info("  Using ORIGINAL OCR results (%d vs %d detections)", n_orig, n_pre)

        words: List[str] = []
        abs_boxes: List[List[float]] = []

        for result in results:
            if not isinstance(result, (list, tuple)) or len(result) < 3:
                continue

            bbox, text, conf = result[0], result[1], result[2]
            try:
                conf_val = float(conf)
            except (TypeError, ValueError):
                continue

            if conf_val < self.min_ocr_confidence:
                continue

            cleaned = (text or "").strip()
            if not cleaned:
                continue

            words.append(cleaned)
            abs_boxes.append(_bbox_from_easyocr_polygon(bbox))

        log.info("EasyOCR found %d words (min_confidence=%.2f)", len(words), self.min_ocr_confidence)
        for i, (w, b) in enumerate(zip(words, abs_boxes)):
            log.debug("  OCR[%d]: '%s'  abs_bbox=[%.0f, %.0f, %.0f, %.0f]", i, w, b[0], b[1], b[2], b[3])

        return words, abs_boxes

    def _predict_word_labels(self, image: Image.Image, words: List[str], boxes: List[List[int]]) -> List[str]:
        encoding = self.processor(
            images=image,
            text=words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )

        model_inputs = {k: v.to(self.device) for k, v in encoding.items()}
        with torch.no_grad():
            logits = self.model(**model_inputs).logits

        pred_ids = logits.argmax(-1)[0].detach().cpu().tolist()
        word_ids = encoding.word_ids(batch_index=0)

        word_labels = ["O"] * len(words)
        previous_word_idx = None
        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                continue
            if word_idx == previous_word_idx:
                continue

            label_id = int(pred_ids[token_idx])
            word_labels[word_idx] = self.id2label.get(label_id, "O")
            previous_word_idx = word_idx

        log.info("=== LayoutLMv3 PREDICTIONS ===")
        for i, (w, lbl, box) in enumerate(zip(words, word_labels, boxes)):
            if lbl != "O":
                log.info("  [%d] '%s' → %s  bbox=%s", i, w, lbl, box)

        return word_labels

    def extract(self, image_path: str) -> Dict[str, Any]:
        resolved_path = _resolve_image_path(image_path)
        log.info("=" * 70)
        log.info("EXTRACTING: %s", resolved_path)
        log.info("=" * 70)

        image = self._open_image(str(resolved_path))
        width, height = image.size
        log.info("Image size: %d x %d", width, height)

        words, abs_boxes = self._run_easyocr(str(resolved_path))
        if not words:
            return {
                "store_name": "",
                "date": "",
                "line_items": [],
                "grand_total": 0.0,
            }

        boxes = [normalize_bbox(b, width, height) for b in abs_boxes]
        labels = self._predict_word_labels(image, words, boxes)
        return build_receipt_json(words, boxes, labels)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Robust EasyOCR -> LayoutLMv3 receipt inference")
    parser.add_argument("--image", required=True, help="Path to receipt image")
    parser.add_argument("--model-dir", default="./smartbiz_layoutlmv3_model")
    parser.add_argument("--min-ocr-confidence", type=float, default=0.2)
    parser.add_argument("--quiet", action="store_true", help="Suppress debug logging (show INFO only)")
    args = parser.parse_args()

    if args.quiet:
        logging.getLogger("robust_inference").setLevel(logging.INFO)

    extractor = RobustReceiptExtractor(
        model_dir=args.model_dir,
        min_ocr_confidence=args.min_ocr_confidence,
    )

    try:
        result = extractor.extract(args.image)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        raise SystemExit(2)

    print("\n" + "=" * 70)
    print("  FINAL JSON OUTPUT")
    print("=" * 70)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
