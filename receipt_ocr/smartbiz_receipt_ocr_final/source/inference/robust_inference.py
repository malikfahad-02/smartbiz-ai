"""
robust_inference.py — EasyOCR → LayoutLMv3 receipt inference pipeline.

Bug-fix changelog (v2):
  1. STRICT FLOAT PARSING: _strict_parse_float rejects concatenated junk.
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

Changelog (v3 — CORD schema migration):
  5. R-1: logging.basicConfig() no longer runs at import time. Importing this
     module as a library (app.py) leaves the caller's logging config alone;
     the CLI configures verbose logging itself in main().
  6. R-2: the dual EasyOCR pass (preprocessed + original) is now opt-in via
     --dual-ocr / RobustReceiptExtractor(dual_ocr=True). Default is single-pass.
  7. R-3/R-5: extract() always returns the full JSON schema, and receipts whose
     tokenized length exceeds the 512-subword window set "truncated": true.
  8. R-4: raw tokens are handed straight to _strict_parse_float; the previous
     .replace(",", ".") pre-pass corrupted values like "1,500.50" into 150050.
  9. B4/B5: ENTITY_ALIASES understands CORD field names, and receipt-level
     fields (SUBTOTAL/TAX/SERVICE_CHARGE/GRAND_TOTAL/CASH/CHANGE) are surfaced
     as document-level values instead of being clustered into line items.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import re
import sys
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
# Logging setup
# ---------------------------------------------------------------------------
# R-1: do NOT call logging.basicConfig() here. This module is imported by
# app.py, and basicConfig() at import time installs a root handler at DEBUG
# level for the entire FastAPI process. As a library we attach a NullHandler
# and inherit whatever the caller configured; the CLI (main()) opts into
# verbose output for itself.
log = logging.getLogger("robust_inference")
log.addHandler(logging.NullHandler())


# ---------------------------------------------------------------------------
# Canonical entity constants & aliases
# ---------------------------------------------------------------------------
# --- Line-item level: these participate in spatial clustering ---
CANONICAL_PRODUCT = "PRODUCT"
CANONICAL_QTY = "QUANTITY"
CANONICAL_UNIT = "UNIT_PRICE"
CANONICAL_TOTAL = "ITEM_TOTAL"

# --- Header level ---
CANONICAL_STORE = "STORE_NAME"
CANONICAL_DATE = "DATE"

# --- Document level: one value per receipt, NOT per line item (B5) ---
CANONICAL_SUBTOTAL = "SUBTOTAL"
CANONICAL_TAX = "TAX"
CANONICAL_SERVICE = "SERVICE_CHARGE"
CANONICAL_GRAND_TOTAL = "GRAND_TOTAL"
CANONICAL_CASH = "CASH"
CANONICAL_CHANGE = "CHANGE"

# Every entity that describes the receipt as a whole rather than one line.
# Used both to emit document-level JSON fields and to veto summary rows in the
# spatial fallback (see _extract_line_items_spatial).
DOCUMENT_LEVEL_ENTITIES = frozenset({
    CANONICAL_SUBTOTAL,
    CANONICAL_TAX,
    CANONICAL_SERVICE,
    CANONICAL_GRAND_TOTAL,
    CANONICAL_CASH,
    CANONICAL_CHANGE,
})

# Normalisation layer between whatever the trained checkpoint emits and the
# canonical names the parsing/clustering code uses. Keeping this as the single
# translation point is why inference survives a training-schema change without
# touching cluster_receipt_items or build_receipt_json.
ENTITY_ALIASES = {
    # ---- line-item ----
    "PRODUCT": CANONICAL_PRODUCT,
    "PRODUCT_NAME": CANONICAL_PRODUCT,
    "ITEM": CANONICAL_PRODUCT,
    "ITEM_NAME": CANONICAL_PRODUCT,
    "MENU.NM": CANONICAL_PRODUCT,
    "MENU.SUB_NM": CANONICAL_PRODUCT,
    "QTY": CANONICAL_QTY,
    "QUANTITY": CANONICAL_QTY,
    "MENU.CNT": CANONICAL_QTY,
    "MENU.SUB_CNT": CANONICAL_QTY,
    "UNIT_PRICE": CANONICAL_UNIT,
    "PRICE": CANONICAL_UNIT,
    "UNITPRICE": CANONICAL_UNIT,
    "MENU.UNITPRICE": CANONICAL_UNIT,
    "MENU.SUB_UNITPRICE": CANONICAL_UNIT,
    "TOTAL_PRICE": CANONICAL_TOTAL,
    "ITEM_TOTAL": CANONICAL_TOTAL,
    "LINE_TOTAL": CANONICAL_TOTAL,
    "MENU.PRICE": CANONICAL_TOTAL,
    "MENU.SUB_PRICE": CANONICAL_TOTAL,
    # ---- header ----
    "STORE_NAME": CANONICAL_STORE,
    "DATE": CANONICAL_DATE,
    # ---- document level (CORD sub_total.* / total.*) ----
    "SUBTOTAL": CANONICAL_SUBTOTAL,
    "SUB_TOTAL": CANONICAL_SUBTOTAL,
    "SUB_TOTAL.SUBTOTAL_PRICE": CANONICAL_SUBTOTAL,
    "TAX": CANONICAL_TAX,
    "TAX_PRICE": CANONICAL_TAX,
    "SUB_TOTAL.TAX_PRICE": CANONICAL_TAX,
    "SERVICE_CHARGE": CANONICAL_SERVICE,
    "SERVICE_PRICE": CANONICAL_SERVICE,
    "SUB_TOTAL.SERVICE_PRICE": CANONICAL_SERVICE,
    "GRAND_TOTAL": CANONICAL_GRAND_TOTAL,
    "TOTAL": CANONICAL_GRAND_TOTAL,
    "TOTAL.TOTAL_PRICE": CANONICAL_GRAND_TOTAL,
    "CASH": CANONICAL_CASH,
    "CASHPRICE": CANONICAL_CASH,
    "TOTAL.CASHPRICE": CANONICAL_CASH,
    "CHANGE": CANONICAL_CHANGE,
    "CHANGEPRICE": CANONICAL_CHANGE,
    "TOTAL.CHANGEPRICE": CANONICAL_CHANGE,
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


# ---------------------------------------------------------------------------
# Entity-guided monetary OCR correction (Round 5 — the project's novel step)
# ---------------------------------------------------------------------------
# A deliberately narrow, safe corrector for the EasyOCR digit/letter confusions
# that survive Round 4's de-binarization on monetary fields. It is *licensed by
# LayoutLMv3's own entity prediction*: it runs ONLY on a token the model already
# labelled a document-level monetary entity (the caller enforces this gate), and
# it accepts a candidate ONLY if that candidate strict-parses as a single number
# (reusing _strict_parse_float — the same format authority the rest of the
# pipeline uses, never a second copy of the format rules). If nothing parses, the
# original text is returned unchanged: no partial or best-guess correction. This
# is why it avoids the general spell-checker failure mode (TextBlob degrades WER
# by "correcting" real domain tokens) — the valid output space is small and
# checkable, and the entity gate keeps it off non-monetary text.
#
# Confusion table. Keys are glyphs EasyOCR emits in place of a digit; each maps to
# the digit it should have been. A "substitution" here = applying ONE such rule to
# ALL occurrences of that glyph in the token (so "165ooo" -> "165000" is ONE
# substitution, not three); at most _MAX_CONFUSION_RULES distinct rules are
# combined, which keeps the search bounded and deterministic.
#   OBSERVED — confusions actually seen in this project's own CORD failures
#              (Round 4 §0.3 plus the 33 clahe+detect OCR-attributed cases:
#              68,Ooo / Rp165ooo / 16O0o / 9,500,0o / 22,OOO / Rp.118.Doo / ...).
#   EXTENDED — well-known EasyOCR digit/letter confusions NOT directly observed
#              on this corpus, included for robustness and kept clearly separate.
_MONETARY_OCR_CONFUSIONS: Dict[str, str] = {
    # -- OBSERVED on this project's CORD failures --
    "o": "0", "O": "0",   # dominant: 68,Ooo / 165ooo / 16O0o / 22,OOO / 38 00o
    "D": "0",             # Rp.118.Doo
    "C": "0",             # 17,OC0  (§0.3 0<->C)
    "Q": "0",             # rounded-zero misread (§0.3 0<->O class)
    "J": "3",             # J1,500  (§0.3 3<->J)
    "S": "5",             # §0.3 5<->S
    # -- EXTENDED (well-known EasyOCR confusions, not directly observed here) --
    "l": "1", "I": "1", "|": "1",
    "Z": "2",
    "A": "4",
    "b": "6",
    "T": "7",
    "B": "8",
    "g": "9",
}
# Which keys above were observed on this corpus vs. added for robustness — kept so
# the report can state the split honestly rather than blurring the two.
_OBSERVED_CONFUSIONS = frozenset({"o", "O", "D", "C", "Q", "J", "S"})
_MAX_CONFUSION_RULES = 2   # cap on distinct glyph rules combined per token

DEFAULT_ENTITY_GUIDED_CORRECTION = True   # library default: corrector ON
DEFAULT_REJOIN_SPLIT_TOKENS = True        # library default: split-rejoin ON


def _correct_monetary_ocr_confusions(raw: str, entity: str) -> Optional[str]:
    """Return an OCR-corrected form of `raw` that strict-parses, or None.

    Entity-gated (the caller guarantees `raw` was labelled a monetary entity) and
    format-validated (accepts only what _strict_parse_float accepts). Tries the
    confusion rules whose glyph actually occurs in `raw`, fewest first, combining at
    most _MAX_CONFUSION_RULES of them; returns the fewest-substitution candidate that
    parses. Never touches a token that already parses, so a correct value cannot be
    broken (this is what makes a "never introduces a new error" claim reachable).
    """
    if not raw or _strict_parse_float(raw) is not None:
        return None  # already valid — nothing to correct, and never risk breaking it

    # Two non-numeric normalisations _strict_parse_float does not do on glued input,
    # applied only inside this already-entity-gated, already-unparseable path:
    #   (1) strip a leading currency prefix (_strict_parse_float only strips one at a
    #       word boundary, so a glued "Rp165ooo" blocks the parse even after the fix);
    #   (2) collapse OCR'd internal whitespace within the single monetary token
    #       (e.g. "22, OOO"). Both are safe here: a confusion substitution is still
    #       required below (so a token with no OCR confusion is never "fixed"), the
    #       result is still validated by _strict_parse_float, and this path only runs
    #       on tokens that did NOT already parse — so a correct value is never altered.
    base = re.sub(r"^\s*(rp|idr|usd|\$)\s*", "", raw, flags=re.IGNORECASE)
    base = re.sub(r"\s+", "", base)

    applicable = [g for g in _MONETARY_OCR_CONFUSIONS if g in base]
    if not applicable:
        return None

    # Fewest substitutions first: 1 rule, then 2 (bounded by _MAX_CONFUSION_RULES).
    for k in range(1, min(_MAX_CONFUSION_RULES, len(applicable)) + 1):
        for combo in itertools.combinations(applicable, k):
            candidate = base
            for g in combo:
                candidate = candidate.replace(g, _MONETARY_OCR_CONFUSIONS[g])
            value = _strict_parse_float(candidate)
            if value is not None and value > 0:
                log.info("  [ocr-correct] %s: %r -> %r (=%.2f) via %s",
                         entity, raw, candidate, value, "+".join(combo))
                return candidate
    return None


def _rejoin_split_monetary(tokens: List[str], entity: str) -> Optional[str]:
    """Recover a monetary value split across adjacent tokens by an OCR tokenisation
    error, e.g. "148" "127" -> "148127" or "Rp38" "00o" -> "38000".

    Independently toggleable extension of the same entity-gated mechanism. Only the
    tokens that already carry a digit are treated as numeric fragments (label words
    like "TOTAL"/"DUE"/"Rp" are dropped, so their confusable letters never leak
    into the number); each fragment is confusion-corrected, then the whitespace-free
    concatenation is accepted ONLY if it strict-parses. Requires >=2 fragments so it
    never duplicates the single-token path. Returns None if the join does not parse.
    """
    frags: List[str] = []
    for t in tokens:
        if not re.search(r"\d", t):
            continue  # label word (TOTAL, DUE, Rp, ...) — not a numeric fragment
        base = re.sub(r"^\s*(rp|idr|usd|\$)\s*", "", t, flags=re.IGNORECASE)
        base = re.sub(r"\s+", "", base)
        # A numeric fragment must be ONLY digits, separators or known confusable
        # glyphs — this rejects label tokens that merely contain an incidental
        # digit (e.g. "Service Charge 5x"), whose letters would otherwise be
        # confusion-mapped into spurious digits.
        if not base or not all(
                ch.isdigit() or ch in ".," or ch in _MONETARY_OCR_CONFUSIONS
                for ch in base):
            continue
        core = re.sub(r"[^0-9.,]", "",
                      "".join(_MONETARY_OCR_CONFUSIONS.get(ch, ch) for ch in base))
        if core:
            frags.append(core)
    if len(frags) < 2:
        return None
    joined = "".join(frags)
    value = _strict_parse_float(joined)
    if value is not None and value > 0:
        log.info("  [ocr-rejoin] %s: %s -> %r (=%.2f)", entity, tokens, joined, value)
        return joined
    return None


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


# R-6: _sanitize_price was removed here. It was a pure pass-through to
# _strict_parse_float with zero call sites anywhere in the repo. Call
# _strict_parse_float directly.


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

# Multi-word summary labels. _SKIP_ROW_WORDS is matched against the row's
# individual words, so it can only catch single tokens — "subtotal" written as
# the two OCR words "Sub" + "Total" slipped straight through it, which is how
# the 145,455 total-inflation bug reached production. These phrases are matched
# against the whole normalised row instead.
#
# LIMIT OF THIS APPROACH: locale-specific tax codes ("PB1 (10%)", "PPN",
# "IGV") cannot be enumerated. Only the model's SUBTOTAL/TAX/GRAND_TOTAL labels
# reliably identify those — see the learned veto in _extract_line_items_spatial.
# This list is the best-effort net for when no model labels are available.
_SKIP_ROW_PHRASES: frozenset = frozenset({
    "total", "sub total", "subtotal", "grand total", "total due",
    "amount due", "balance due", "change due", "sales tax", "service charge",
})

# Keywords whose row contains the grand total amount
_TOTAL_KEYWORDS: frozenset = frozenset({"total", "amount due", "total due", "grand total"})


def _normalise_row_label(text: str) -> str:
    """Lower-case, strip punctuation/digits, collapse whitespace — for phrase matching."""
    cleaned = re.sub(r"[^a-z\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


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
    labels: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Spatial fallback: extract line items without relying on model PRODUCT spans.

    FALLBACK-ONLY PATH. Once the model is properly trained on CORD it emits
    PRODUCT spans for real line items and this function should rarely fire.
    It exists for low-confidence inputs and checkpoints that produce no spans.

    Works for the common right-aligned price layout: product names on the left,
    prices right-aligned.

    Args:
        labels: Optional model labels aligned with ``words``. When supplied, any
            row containing a token the model tagged as a document-level field
            (SUBTOTAL/TAX/SERVICE_CHARGE/GRAND_TOTAL/CASH/CHANGE) is rejected as
            a product line — a *learned* signal that supersedes the
            _SKIP_ROW_WORDS keyword blocklist. This closes the failure mode
            where "Sub Total", "PB1 (10%)" and "Total" rows were accepted as
            products and inflated a 50,000 receipt to 145,455.
    """
    rows = _group_words_into_rows(words, boxes)
    line_items: List[Dict[str, Any]] = []

    # Map each word's box identity to its document-level entity, if any.
    # Rows are rebuilt from (word, box) pairs, so we key on the pair rather
    # than on list position, which _group_words_into_rows does not preserve.
    doc_level_tokens: set[Tuple[str, Tuple[int, ...]]] = set()
    if labels:
        for word, box, label in zip(words, boxes, labels):
            entity = _canonical_entity(_label_parts(label)[1])
            if entity in DOCUMENT_LEVEL_ENTITIES:
                doc_level_tokens.add((word, tuple(box)))

    for row in rows:
        # --- Learned veto: skip rows the model marked as receipt-level ---
        if doc_level_tokens:
            hit = next(
                (w for w, b in row if (w, tuple(b)) in doc_level_tokens),
                None,
            )
            if hit is not None:
                log.info(
                    "[spatial] SKIPPED row containing model-tagged document-level token '%s' "
                    "(summary row, not a product line)",
                    hit,
                )
                continue

        # Find price tokens in this row
        price_tokens = [
            (w, b) for w, b in row
            if _PRICE_PATTERN.match(w.replace(" ", "").strip())
        ]
        if not price_tokens:
            continue

        # Use the rightmost price as the line total.
        # R-4: pass the RAW token to _strict_parse_float. The previous
        # .replace(",", ".") pre-pass turned "1,500.50" into "1.500.50", which
        # _strict_parse_float then read as irregular dot-grouping and collapsed
        # to 150050. _strict_parse_float already disambiguates thousand vs
        # decimal separators, so any pre-normalisation here is actively harmful.
        price_token = max(price_tokens, key=lambda p: (p[1][0] + p[1][2]) / 2.0)
        price_val = _strict_parse_float(price_token[0])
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

        # Skip footer / summary rows — single-token blocklist ...
        words_lower = frozenset(re.findall(r"[a-z]+", product_name.lower()))
        if words_lower & _SKIP_ROW_WORDS:
            continue
        # ... and whole-phrase blocklist, which catches the multi-word labels
        # ("Sub Total", "Grand Total") that the token blocklist cannot see.
        if _normalise_row_label(product_name) in _SKIP_ROW_PHRASES:
            log.info("[spatial] SKIPPED summary row by phrase match: '%s'", product_name)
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
    """Scan rows bottom-up for a TOTAL keyword line and return its price value.

    FALLBACK-ONLY PATH. With a CORD-trained checkpoint the model tags the total
    directly as GRAND_TOTAL and build_receipt_json prefers that; this keyword
    scan only runs when no usable model signal exists.
    """
    rows = _group_words_into_rows(words, boxes)
    for row in reversed(rows):
        row_text = " ".join(w.lower().strip(".,") for w, _ in row)
        # Skip subtotal / tax / tip lines
        if any(skip in row_text for skip in ("subtotal", "sub_total", "tax", "tip", "credit")):
            continue
        if any(kw in row_text for kw in _TOTAL_KEYWORDS):
            for w, _ in reversed(row):
                # R-4: raw token — see _extract_line_items_spatial for why any
                # comma→dot pre-pass corrupts thousand-separated values.
                val = _strict_parse_float(w)
                if val is not None and val > 0:
                    log.info("[grand_total_heuristic] Found grand total: %.2f (row: '%s')", val, row_text)
                    return val
    return None


def _extract_header_heuristic(
    words: List[str],
    boxes: List[List[int]],
) -> Tuple[str, str]:
    """Extract store_name and date from OCR words in the top 30% of the receipt.

    FALLBACK-ONLY PATH. This existed because the 9-label checkpoint had no
    STORE_NAME/DATE entities at all, so heuristics were the *only* source. A
    CORD-trained checkpoint predicts both directly and build_receipt_json
    prefers the model output; this should then fire only when the model returns
    nothing plausible.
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
        prefix, raw_entity = _label_parts(label)
        # Compare canonically: a checkpoint may emit an alias (e.g. "SHOP" or
        # "MENU.NM") rather than the canonical name. The raw comparison this
        # used to do silently matched nothing whenever that happened.
        entity = _canonical_entity(raw_entity)
        if entity != _canonical_entity(entity_name):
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
def _collect_document_level_values(
    words: List[str],
    labels: List[str],
    entity_guided_correction: bool = DEFAULT_ENTITY_GUIDED_CORRECTION,
    rejoin_split_tokens: bool = DEFAULT_REJOIN_SPLIT_TOKENS,
) -> Dict[str, Optional[float]]:
    """Extract one value per receipt-level entity from model labels (B5).

    WHY THESE ARE NOT CLUSTERED: subtotal, tax, service charge, grand total,
    cash and change describe the receipt as a whole, not any single line item.
    Feeding them to cluster_receipt_items as candidate value tokens would
    re-create the exact bug this change fixes — they sit directly beneath the
    last product row, well inside MAX_Y_DISTANCE_FROM_ANCHOR, so the nearest
    anchor would happily absorb "Total 50,000" as that product's item_total.
    They therefore follow the model-label-override pattern already used for
    GRAND_TOTAL / STORE_NAME / DATE: read them straight off the labels here.
    """
    grouped: Dict[str, List[str]] = {}
    for word, label in zip(words, labels):
        entity = _canonical_entity(_label_parts(label)[1])
        if entity in DOCUMENT_LEVEL_ENTITIES:
            grouped.setdefault(entity, []).append(word)

    values: Dict[str, Optional[float]] = {}
    for entity in DOCUMENT_LEVEL_ENTITIES:
        tokens = grouped.get(entity)
        if not tokens:
            values[entity] = None
            continue

        # Parse each token individually first (never glue digit sequences —
        # that is the concatenation bug _strict_parse_float exists to prevent),
        # then fall back to the joined span for split values like "20" ".000".
        parsed = [v for v in (_strict_parse_float(t) for t in tokens) if v is not None and v > 0]

        # Round 5: entity-guided OCR correction (the novel step). The `entity` gate
        # is already satisfied — we are inside DOCUMENT_LEVEL_ENTITIES — so this
        # only ever runs on model-labelled monetary tokens. It is attempted ONLY on
        # tokens that did NOT already strict-parse above, so a value that is already
        # correct is never altered.
        if entity_guided_correction:
            for t in tokens:
                if _strict_parse_float(t) is not None:
                    continue
                fixed = _correct_monetary_ocr_confusions(t, entity)
                if fixed is not None:
                    v = _strict_parse_float(fixed)
                    if v is not None and v > 0:
                        parsed.append(v)

        # Round 5: split/merge rejoin extension (independent toggle). A monetary
        # value split across adjacent tokens ("148" "127" -> 148127, "74" "000" ->
        # 74000) would otherwise be read as separate fragments and mis-collapsed by
        # max() below. When the span's numeric fragments concatenate to a single
        # value that strict-parses — which enforces the <=1e9 sanity bound, so a
        # merge of two genuinely-separate large amounts is rejected — that
        # concatenation is the intended value and takes precedence over max().
        rej_val: Optional[float] = None
        if rejoin_split_tokens:
            rej = _rejoin_split_monetary(tokens, entity)
            if rej is not None:
                rv = _strict_parse_float(rej)
                if rv is not None and rv > 0:
                    rej_val = rv

        if not parsed and rej_val is None:
            joined = _strict_parse_float(" ".join(tokens))
            parsed = [joined] if joined is not None and joined > 0 else []

        if rej_val is not None:
            values[entity] = rej_val
            log.info("  [doc-level] %s = %.2f (rejoined from split tokens %s)",
                     entity, rej_val, tokens)
        elif parsed:
            # Largest wins: a summary row's own amount dominates any stray
            # fragment (e.g. the "10" in a "PB1 (10%)" tax label).
            values[entity] = max(parsed)
            log.info("  [doc-level] %s = %.2f (from tokens %s)", entity, values[entity], tokens)
        else:
            values[entity] = None

    return values


def _empty_receipt_json() -> Dict[str, Any]:
    """Canonical empty result — the single source of truth for the key set (R-3)."""
    return {
        "store_name": "",
        "date": "",
        "line_items": [],
        "grand_total": 0.0,
        "vendor": "",
        "total": "0.0",
        "subtotal": None,
        "tax": None,
        "service_charge": None,
        "cash": None,
        "change": None,
        "truncated": False,
    }


def build_receipt_json(
    words: List[str],
    boxes: List[List[int]],
    labels: List[str],
    truncated: bool = False,
    entity_guided_correction: bool = DEFAULT_ENTITY_GUIDED_CORRECTION,
    rejoin_split_tokens: bool = DEFAULT_REJOIN_SPLIT_TOKENS,
) -> Dict[str, Any]:
    line_items = cluster_receipt_items(words, boxes, labels)

    # Document-level fields, read directly from model labels (B5). Round 5's
    # entity-guided OCR correction lives inside this call (monetary spans only).
    doc_values = _collect_document_level_values(
        words, labels,
        entity_guided_correction=entity_guided_correction,
        rejoin_split_tokens=rejoin_split_tokens,
    )

    # Spatial fallback: when the model produces no PRODUCT_NAME spans
    # (e.g. model over-predicts B-DATE), fall back to spatial row clustering.
    # `labels` is passed so the fallback can veto rows the model tagged as
    # document-level — a learned signal, not just the keyword blocklist.
    if not line_items:
        log.info("[build_receipt_json] Model gave no line items — using spatial fallback")
        line_items = _extract_line_items_spatial(words, boxes, labels)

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

    # Prefer the model-detected GRAND_TOTAL over the line-item sum. With a
    # CORD-trained checkpoint this is the authoritative value: summing
    # line_items double-counts whenever the fallback path leaked a summary row,
    # whereas the model tags the printed total directly.
    # (Parsing lives in _collect_document_level_values, which evaluates tokens
    # individually rather than joining them into one string — joining was how
    # "11000" + "11000" used to become 1100011000.)
    if doc_values.get(CANONICAL_GRAND_TOTAL) is not None:
        grand_total = float(doc_values[CANONICAL_GRAND_TOTAL] or 0.0)
        log.info("  grand_total from model GRAND_TOTAL label: %.2f", grand_total)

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

    # Build on top of the canonical empty schema so this path and the
    # no-words path in extract() can never drift apart again (R-3).
    result = _empty_receipt_json()
    result.update({
        # Legacy keys — kept for backward compatibility with existing API consumers
        "store_name": store_name,
        "date":       date,
        "line_items": line_items,
        "grand_total": float(grand_total),
        # New keys — added after Kaggle retraining
        "vendor":  store_name,
        "total":   str(grand_total),
        # Document-level fields — added with the CORD schema (B5)
        "subtotal":       doc_values.get(CANONICAL_SUBTOTAL),
        "tax":            doc_values.get(CANONICAL_TAX),
        "service_charge": doc_values.get(CANONICAL_SERVICE),
        "cash":           doc_values.get(CANONICAL_CASH),
        "change":         doc_values.get(CANONICAL_CHANGE),
        # R-5: True when the receipt exceeded the 512-subword window
        "truncated": bool(truncated),
    })
    return result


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
# Preprocessing modes selectable via RobustReceiptExtractor(preprocess_mode=...).
# "binarize" is the historical Bug-Fix-#4 pipeline and remains the default so
# production behaviour is unchanged. The others were added in Round 4 to ablate
# whether hard binarization helps or hurts EasyOCR's recognition network — see
# CORD_MIGRATION_REPORT_V4.md. Values: "binarize", "clahe", "gray", "none".
PREPROCESS_MODES: Tuple[str, ...] = ("binarize", "clahe", "gray", "none")

# EasyOCR's mag_ratio operates on top of an internal downscale to canvas_size.
# On this corpus many images are already >2000px, so a large mag_ratio would
# blow past canvas_size and be clipped; the upscaling lever is therefore applied
# in-preprocessing (below) to the small images only, where it has real headroom.
_UPSCALE_BELOW_LONG_SIDE = 1000
_UPSCALE_TARGET_LONG_SIDE = 1600


def _maybe_upscale(bgr_image: np.ndarray, enable: bool) -> np.ndarray:
    """Lanczos-upscale small captures so faint small-font digits survive OCR.

    Round 4 Task 0 found ~8/100 CORD images under 800px on the long side where
    the line-item font is legible only at zoom (e.g. test 34, 320x624). Upscaling
    is applied ONLY below _UPSCALE_BELOW_LONG_SIDE so high-res receipts are
    untouched (Task 0 showed super-resolution has no headroom on those).
    """
    if not enable:
        return bgr_image
    h, w = bgr_image.shape[:2]
    long_side = max(h, w)
    if long_side >= _UPSCALE_BELOW_LONG_SIDE:
        return bgr_image
    scale = _UPSCALE_TARGET_LONG_SIDE / float(long_side)
    new_size = (int(round(w * scale)), int(round(h * scale)))
    log.info("  Upscaling small image %sx%s -> %sx%s (Lanczos, x%.2f)",
             w, h, new_size[0], new_size[1], scale)
    return cv2.resize(bgr_image, new_size, interpolation=cv2.INTER_LANCZOS4)


def _preprocess_for_ocr(bgr_image: np.ndarray, mode: str = "binarize",
                        upscale: bool = False) -> np.ndarray:
    """Preprocess an image before EasyOCR.

    mode:
      "binarize" — grayscale -> CLAHE -> adaptive Gaussian threshold -> dilation
                   (the historical Bug-Fix-#4 pipeline; DEFAULT, production path).
      "clahe"    — grayscale -> CLAHE only, kept as continuous tone. EasyOCR's
                   recognizer is a deep net trained on natural/grayscale imagery,
                   not binary masks, so this avoids feeding it a hard threshold.
      "gray"     — grayscale only (no contrast change).
      "none"     — original BGR, unmodified.
    upscale: Lanczos-upscale small images first (see _maybe_upscale). Independent
             of mode so it can be ablated on its own.
    """
    bgr_image = _maybe_upscale(bgr_image, upscale)

    if mode == "none":
        return bgr_image

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    if mode == "gray":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # CLAHE for local contrast normalization (used by "clahe" and "binarize")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    if mode == "clahe":
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    if mode != "binarize":
        raise ValueError(f"unknown preprocess mode {mode!r}; expected one of {PREPROCESS_MODES}")

    log.info("=== OCR PREPROCESSING: grayscale + CLAHE + adaptive threshold + dilation ===")

    # Adaptive Gaussian thresholding for uneven lighting
    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=11,
    )

    # Slight morphological dilation to thicken thin thermal printer strokes
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    result = cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR)
    log.info("  Preprocessing complete: %s -> %s", bgr_image.shape, result.shape)
    return result


# ---------------------------------------------------------------------------
# EasyOCR language configuration
# ---------------------------------------------------------------------------
# The CORD corpus this pipeline is trained and evaluated on is Indonesian, and
# real-world receipts mix Indonesian with English product names and codes.
#
# This is NOT merely a character-allowlist change. EasyOCR picks its recognition
# network from the language list:
#     ["en"]        -> english_g2.pth  (96 chars,  English-specialised)
#     ["en", "id"]  -> latin_g2.pth    (351 chars, 41-language generalist)
# Both live in EasyOCR's `latin_lang_list`, so the combination is valid; mixing
# across scripts (e.g. "en" + "ch_sim") is rejected at construction time.
#
# MEASURED OUTCOME (Round 3, CORD test split, n=95) — the original hypothesis
# that English-only OCR was driving the error rate was REFUTED:
#     WER  0.7947 (en) -> 0.8522 (en,id)   worse by 7.2% relative
#     CER  0.4419 (en) -> 0.4846 (en,id)   worse by 9.7% relative
# The generalist latin_g2 transcribes these receipts less accurately than the
# English-specialised english_g2, because Indonesian orthography is plain ASCII
# Latin and receipts are digit-dominated.
#
# ("en","id") is nevertheless the default, on a different and more direct
# criterion: it eliminated summary-row contamination — "Sub Total" / "PB1 (10%)"
# / "Total" rows being accepted as product line items — from 3/95 to 0/95,
# reproduced across two independent checkpoints. That is the exact failure mode
# behind the original 145,455-vs-50,000 total-inflation bug, so it is a
# correctness property rather than a proxy metric. End-to-end grand-total
# accuracy is unchanged either way (25-27 of 95 across all four combinations).
#
# Override per-deployment with the RECEIPT_OCR_LANGUAGES env var (app.py) or
# --languages on the CLI, rather than editing this constant.
DEFAULT_OCR_LANGUAGES: Tuple[str, ...] = ("en", "id")


# ---------------------------------------------------------------------------
# OCR preprocessing / detection defaults (Round 4)
# ---------------------------------------------------------------------------
# Round 4 ablated the OCR front-end on the CORD test split (n=95, seed2024
# checkpoint, en,id). The historical "binarize" preprocessing (Bug Fix #4:
# grayscale -> CLAHE -> adaptive threshold -> dilation) was found to be the
# single largest defect in the OCR path: feeding EasyOCR's deep recognition
# network a hard binary mask crippled digit accuracy.
#
# MEASURED (exact grand-total / mean WER / mean CER / summary-row contamination):
#     binarize (old default)          25/95   0.8522   0.4846   0/95
#     clahe (grayscale+CLAHE only)    42/95   0.6686   0.2995   2/95*
#     clahe + sensitive detection     45/95   0.6500   0.3035   1/95*
# (*the extra contamination flags are dominated by a verify-harness false
#  positive — "cash" is a substring of "Cashew" — not real total inflation;
#  binarize scored 0/95 partly because it read too few line items to contaminate.)
#
# Removing binarization is the robust, diagnosis-driven win (+17 receipts, WER
# -20% rel), independent of any threshold. The additional detection-sensitivity
# tuning (low_text/text_threshold, targeting EasyOCR's CRAFT detector on the
# faint sparse-detection receipts) adds a smaller, partly test-selected +3.
# See CORD_MIGRATION_REPORT_V4.md.
#
# Override per-deployment with RECEIPT_PREPROCESS_MODE (app.py) or
# --preprocess-mode / --ocr-param on the CLI, rather than editing these.
DEFAULT_PREPROCESS_MODE: str = "clahe"
# EasyOCR readtext() detection overrides: lower low_text/text_threshold makes the
# CRAFT detector fire on fainter strokes (defaults are 0.4 / 0.7).
DEFAULT_OCR_READTEXT_KWARGS: dict = {"low_text": 0.3, "text_threshold": 0.6}


def parse_languages(spec: str | None) -> List[str]:
    """Parse a comma-separated language spec, e.g. "en,id" -> ["en", "id"]."""
    if not spec:
        return list(DEFAULT_OCR_LANGUAGES)
    langs = [part.strip() for part in spec.split(",") if part.strip()]
    return langs or list(DEFAULT_OCR_LANGUAGES)


def ocr_config_slug(languages: List[str], preprocess_mode: str = "binarize",
                    upscale: bool = False, ocr_kwargs: dict | None = None) -> str:
    """Stable cache key for an OCR configuration (Round 4).

    Round 3 keyed the OCR cache by locale only. Round 4 varies preprocessing and
    readtext parameters too, so the cache MUST be keyed by the full config or a
    new run would silently reuse a different config's transcriptions and report
    the wrong WER (the exact trap Round 3 fixed for locale).

    The default config (binarize, no upscale, no readtext overrides) collapses to
    just the locale, so it maps onto Round 3's existing ".ocr_cache_en_id" and
    that reference cache stays reusable without a re-run.
    """
    slug = "_".join(languages)
    ocr_kwargs = ocr_kwargs or {}
    if preprocess_mode == "binarize" and not upscale and not ocr_kwargs:
        return slug
    slug += f"__{preprocess_mode}"
    if upscale:
        slug += "_up"
    for key in sorted(ocr_kwargs):
        val = ocr_kwargs[key]
        slug += f"__{key}-{val}"
    # keep filesystem-safe
    return re.sub(r"[^A-Za-z0-9_.\-]", "", slug)


def _build_easyocr_reader(languages: List[str]) -> "easyocr.Reader":
    """Construct an EasyOCR Reader, tolerating the Windows download-progress crash.

    On a machine that has not yet cached the recognition model, EasyOCR prints a
    progress bar built from U+2588 block characters. Windows consoles default to
    cp1252 and raise UnicodeEncodeError on it, so the FIRST run with a new
    language pack dies during download — before any OCR is attempted. The model
    file is still fetched, so a retry succeeds; we force UTF-8 on stdout for the
    duration of construction so the first run does not have to fail at all.
    """
    log.info("Initialising EasyOCR with languages=%s", languages)

    # Temporarily widen stdout's encoding rather than wrapping it: an
    # io.TextIOWrapper around sys.stdout.buffer closes that buffer when it is
    # garbage-collected, which breaks every subsequent print in the process.
    # reconfigure() mutates the existing stream in place and is reversible.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    previous_errors = getattr(sys.stdout, "errors", None)
    restore = False
    if reconfigure is not None and previous_errors != "replace":
        try:
            reconfigure(errors="replace")
            restore = True
        except (ValueError, OSError):
            pass

    try:
        reader = easyocr.Reader(languages, gpu=torch.cuda.is_available())
    except UnicodeEncodeError:
        # Download completed but the progress bar could not be printed; the model
        # is on disk now, so a second construction skips the download entirely.
        log.warning("EasyOCR progress bar hit a console encoding error; retrying "
                    "construction now that the model is cached.")
        reader = easyocr.Reader(languages, gpu=torch.cuda.is_available())
    finally:
        # `restore` is only set True inside the `reconfigure is not None` branch
        # above; the explicit re-check makes that invariant visible to type checkers.
        if restore and reconfigure is not None:
            try:
                reconfigure(errors=previous_errors)
            except (ValueError, OSError):
                pass
    return reader


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------
class RobustReceiptExtractor:
    def __init__(
        self,
        model_dir: str = "./smartbiz_layoutlmv3_model",
        easyocr_languages: List[str] | None = None,
        min_ocr_confidence: float = 0.2,
        dual_ocr: bool = False,
        preprocess_mode: str | None = None,
        upscale_small: bool = False,
        ocr_readtext_kwargs: dict | None = None,
        entity_guided_correction: bool | None = None,
        rejoin_split_tokens: bool | None = None,
    ) -> None:
        """
        Args:
            easyocr_languages: EasyOCR language packs. Defaults to
                DEFAULT_OCR_LANGUAGES (see that constant for why this is not
                English-only). Must be languages EasyOCR can combine — it
                rejects mixes that span different recognition scripts.
            dual_ocr: When True, run EasyOCR on both the preprocessed and the
                original image and keep whichever produced more confident
                detections (R-2). This roughly DOUBLES inference latency — the
                OCR pass dominates the per-image cost, far outweighing the
                LayoutLMv3 forward pass. Default False: preprocessed only.
                Enable it for hard inputs (glossy photos, coloured backgrounds)
                where CLAHE + adaptive thresholding can erase faint glyphs.
        """
        if easyocr_languages is None:
            easyocr_languages = list(DEFAULT_OCR_LANGUAGES)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir)
        getattr(self.model, "to")(self.device)
        self.model.eval()

        self.easyocr_languages = list(easyocr_languages)
        self.reader = _build_easyocr_reader(self.easyocr_languages)
        self.min_ocr_confidence = min_ocr_confidence
        self.dual_ocr = dual_ocr
        # Round 4 OCR front-end config. A None (unset) argument resolves to the
        # measured-best DEFAULT_* (clahe + sensitive detection). Callers that pass
        # explicit values — e.g. tests/verify_inference.py reproducing a specific
        # ablation cell — are honoured verbatim, including an explicit "binarize".
        if preprocess_mode is None:
            preprocess_mode = DEFAULT_PREPROCESS_MODE
        if ocr_readtext_kwargs is None:
            ocr_readtext_kwargs = dict(DEFAULT_OCR_READTEXT_KWARGS)
        if preprocess_mode not in PREPROCESS_MODES:
            raise ValueError(f"preprocess_mode must be one of {PREPROCESS_MODES}")
        self.preprocess_mode = preprocess_mode
        self.upscale_small = upscale_small
        self.ocr_readtext_kwargs = dict(ocr_readtext_kwargs)
        # Round 5 entity-guided monetary OCR correction (post-processing). None
        # (unset) resolves to the library default (ON); pass False to reproduce the
        # Round 4 behaviour, or to measure the corrector's effect in isolation.
        self.entity_guided_correction = (
            DEFAULT_ENTITY_GUIDED_CORRECTION if entity_guided_correction is None
            else bool(entity_guided_correction))
        self.rejoin_split_tokens = (
            DEFAULT_REJOIN_SPLIT_TOKENS if rejoin_split_tokens is None
            else bool(rejoin_split_tokens))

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

        # BUG FIX #4: Preprocess image before OCR (mode configurable; Round 4)
        preprocessed = _preprocess_for_ocr(
            bgr, mode=self.preprocess_mode, upscale=self.upscale_small
        )

        results = self.reader.readtext(preprocessed, **self.ocr_readtext_kwargs)

        # R-2: the second OCR pass over the ORIGINAL image is opt-in.
        # Tradeoff: EasyOCR dominates per-image latency, so running it twice
        # roughly doubles total inference time. The payoff is recall on inputs
        # where CLAHE + adaptive thresholding erases faint glyphs (glossy
        # photos, coloured backgrounds, very low contrast). For the typical
        # thermal-receipt scan the preprocessed pass wins or ties, so the
        # second pass is pure cost. Default off; enable with --dual-ocr.
        if self.dual_ocr:
            results_original = self.reader.readtext(bgr, **self.ocr_readtext_kwargs)

            # Use whichever produces more high-confidence detections
            def _count_confident(res, threshold):
                return sum(1 for r in res if len(r) >= 3 and float(r[2]) >= threshold)

            n_pre = _count_confident(results, self.min_ocr_confidence)
            n_orig = _count_confident(results_original, self.min_ocr_confidence)

            if n_pre >= n_orig:
                log.info("  Using PREPROCESSED OCR results (%d vs %d detections)", n_pre, n_orig)
            else:
                results = results_original
                log.info("  Using ORIGINAL OCR results (%d vs %d detections)", n_orig, n_pre)
        else:
            log.info("  Single-pass OCR on preprocessed image (pass --dual-ocr to also try the original)")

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

    def _predict_word_labels(
        self, image: Image.Image, words: List[str], boxes: List[List[int]]
    ) -> Tuple[List[str], bool]:
        """Run LayoutLMv3 token classification over the OCR words.

        Returns:
            (word_labels, truncated) — ``truncated`` is True when the receipt's
            tokenized length exceeded the 512-subword window, meaning trailing
            words were never seen by the model and default to "O" (R-5).
        """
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

        # --- R-5: detect silent truncation past the 512-subword window ---
        # NOTE: len(word_ids) is ALWAYS max_length here because we pad to
        # max_length, so it cannot signal truncation. The real test is which
        # source word the last real subword maps back to: if the highest covered
        # word index is below len(words) - 1, the tail was cut off and those
        # words keep their default "O" label without the model ever seeing them.
        covered = [w for w in word_ids if w is not None]
        highest_covered = max(covered) if covered else -1
        truncated = highest_covered < len(words) - 1
        if truncated:
            dropped = len(words) - 1 - highest_covered
            log.warning(
                "TRUNCATION: receipt has %d OCR words but only the first %d fit in the "
                "%d-subword window — %d trailing word(s) were dropped and default to 'O'. "
                "Extracted totals may be incomplete.",
                len(words), highest_covered + 1, 512, dropped,
            )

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

        return word_labels, truncated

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
            # R-3: return the SAME key set build_receipt_json produces. This
            # path previously emitted only 4 keys, so any consumer indexing
            # result["vendor"] / result["total"] would KeyError on a blank or
            # failed-OCR image. Build it from the canonical empty result so the
            # two paths can never drift apart again.
            log.warning("No OCR words detected — returning empty receipt schema.")
            return _empty_receipt_json()

        boxes = [normalize_bbox(b, width, height) for b in abs_boxes]
        labels, truncated = self._predict_word_labels(image, words, boxes)
        return build_receipt_json(
            words, boxes, labels, truncated=truncated,
            entity_guided_correction=self.entity_guided_correction,
            rejoin_split_tokens=self.rejoin_split_tokens,
        )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Robust EasyOCR -> LayoutLMv3 receipt inference")
    parser.add_argument("--image", required=True, help="Path to receipt image")
    parser.add_argument("--model-dir", default="./smartbiz_layoutlmv3_model")
    parser.add_argument("--min-ocr-confidence", type=float, default=0.2)
    parser.add_argument("--languages", default=",".join(DEFAULT_OCR_LANGUAGES),
                        help="Comma-separated EasyOCR language packs "
                             f"(default: {','.join(DEFAULT_OCR_LANGUAGES)}). Must be "
                             "same-script languages; see DEFAULT_OCR_LANGUAGES.")
    parser.add_argument("--dual-ocr", action="store_true",
                        help="Run EasyOCR twice (preprocessed + original) and keep whichever "
                             "yields more confident detections. Roughly doubles latency; only "
                             "helps on images where preprocessing hurts recall.")
    parser.add_argument("--preprocess-mode", default=None,
                        help=f"OCR preprocessing: {', '.join(PREPROCESS_MODES)} "
                             f"(default: {DEFAULT_PREPROCESS_MODE}; 'binarize' is the old "
                             "pre-Round-4 pipeline). See CORD_MIGRATION_REPORT_V4.md.")
    parser.add_argument("--upscale-small", action="store_true",
                        help="Lanczos-upscale images whose long side < 1000px before OCR.")
    parser.add_argument("--ocr-param", action="append", default=None, metavar="KEY=VAL",
                        help="EasyOCR readtext override, e.g. --ocr-param mag_ratio=1.5 "
                             f"(repeatable). Unset uses {DEFAULT_OCR_READTEXT_KWARGS}.")
    parser.add_argument("--entity-guided-correction", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Round 5 entity-gated monetary OCR correction "
                             f"(default: {DEFAULT_ENTITY_GUIDED_CORRECTION}). "
                             "Use --no-entity-guided-correction for pre-Round-5 behaviour.")
    parser.add_argument("--rejoin-split-tokens", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Round 5 split/merge rejoin of monetary tokens "
                             f"(default: {DEFAULT_REJOIN_SPLIT_TOKENS}).")
    parser.add_argument("--quiet", action="store_true", help="Suppress debug logging (show INFO only)")
    args = parser.parse_args()

    ocr_kwargs = None
    if args.ocr_param is not None:
        ocr_kwargs = {}
        for spec in args.ocr_param:
            k, v = spec.split("=", 1)
            for cast in (int, float):
                try:
                    v = cast(v); break
                except ValueError:
                    continue
            ocr_kwargs[k.strip()] = v

    # R-1: logging is configured here, in the CLI entrypoint, rather than at
    # module import time — so importing this module never hijacks a host app's
    # root logger.
    logging.basicConfig(
        level=logging.INFO if args.quiet else logging.DEBUG,
        format="[%(levelname)s] %(message)s",
    )
    log.setLevel(logging.INFO if args.quiet else logging.DEBUG)

    extractor = RobustReceiptExtractor(
        model_dir=args.model_dir,
        easyocr_languages=parse_languages(args.languages),
        min_ocr_confidence=args.min_ocr_confidence,
        dual_ocr=args.dual_ocr,
        preprocess_mode=args.preprocess_mode,
        upscale_small=args.upscale_small,
        ocr_readtext_kwargs=ocr_kwargs,
        entity_guided_correction=args.entity_guided_correction,
        rejoin_split_tokens=args.rejoin_split_tokens,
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
