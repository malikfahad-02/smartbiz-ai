"""
test_parsing.py — regression tests for the receipt parsing / inference fixes.

Covers the Part A correctness fixes and the Part B summary-row fix:
  R-1  importing robust_inference must not reconfigure the root logger
  R-3  extract()'s empty path and build_receipt_json must agree on the key set
  R-4  thousand/decimal separators must survive the fallback parsers
  R-6  _sanitize_price is gone
  T-2  augmentation must produce fresh noise per epoch
  B5   model-tagged summary rows must never become line items

Runs under pytest, or standalone (``python tests/test_parsing.py``) so it works
without adding a dev dependency.
"""

from __future__ import annotations

import hashlib
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import robust_inference as ri  # noqa: E402
from train_layoutlm import augment_tokens_and_boxes, _merge_split  # noqa: E402


# ---------------------------------------------------------------------------
# R-4 — strict float parsing
# ---------------------------------------------------------------------------
def test_strict_parse_float_separators():
    """The exact case R-4 corrupted: US-style thousands + decimal."""
    assert ri._strict_parse_float("1,500.50") == 1500.50
    # European: dot thousands, comma decimal
    assert ri._strict_parse_float("1.500,50") == 1500.50
    # Indonesian: dot as thousands separator, no decimals
    assert ri._strict_parse_float("20.000") == 20000.0
    assert ri._strict_parse_float("1.500.000") == 1500000.0
    # Comma as thousands separator
    assert ri._strict_parse_float("11,000") == 11000.0
    # Comma as decimal separator (2dp)
    assert ri._strict_parse_float("38,50") == 38.50
    # Plain decimal, and currency-prefixed
    assert ri._strict_parse_float("45.00") == 45.0
    assert ri._strict_parse_float("$45.00") == 45.0
    assert ri._strict_parse_float("Rp 20.000") == 20000.0


def test_strict_parse_float_rejects_junk():
    """It must refuse anything that is not a single number (the concat bug)."""
    assert ri._strict_parse_float("1100011000000000000000") is None  # > 1e9
    assert ri._strict_parse_float("abc") is None
    assert ri._strict_parse_float("") is None
    assert ri._strict_parse_float("12 34") is None


def test_old_replace_comma_dot_would_have_corrupted():
    """Documents precisely why the .replace(',', '.') pre-pass was removed."""
    corrupted = ri._strict_parse_float("1,500.50".replace(",", "."))
    assert corrupted == 150050.0          # what the old code produced
    assert ri._strict_parse_float("1,500.50") == 1500.50  # what it produces now


def _row(text_x_y):
    words = [w for w, _, _ in text_x_y]
    boxes = [[x, y, x + 55, y + 22] for _, x, y in text_x_y]
    return words, boxes


def test_fallback_parsers_preserve_thousand_separators():
    """R-4 end-to-end: both fallback functions on a synthetic right-aligned row."""
    words, boxes = _row([("Widget", 60, 100), ("1,500.50", 700, 100),
                         ("Total", 60, 300), ("1,500.50", 700, 300)])

    items = ri._extract_line_items_spatial(words[:2], boxes[:2])
    assert len(items) == 1
    assert items[0]["item_total"] == 1500.50, items

    gt = ri._extract_grand_total_heuristic(words, boxes)
    assert gt == 1500.50, gt


# ---------------------------------------------------------------------------
# R-6 — dead code removed
# ---------------------------------------------------------------------------
def test_sanitize_price_removed():
    assert not hasattr(ri, "_sanitize_price")


# ---------------------------------------------------------------------------
# R-1 — importing the module must not hijack root logging
# ---------------------------------------------------------------------------
def test_import_does_not_configure_root_logger():
    """robust_inference is imported at module load above; root must be clean."""
    root = logging.getLogger()
    # No basicConfig() side effect: root keeps its default WARNING and gains no
    # handler from us. (A test runner may add its own, so we only assert that
    # our module's logger is not forcing DEBUG on the root.)
    assert root.level != logging.DEBUG, "import forced DEBUG onto the root logger"
    assert any(isinstance(h, logging.NullHandler) for h in ri.log.handlers)


# ---------------------------------------------------------------------------
# R-3 — consistent return schema
# ---------------------------------------------------------------------------
def test_empty_and_populated_schemas_match():
    empty = ri._empty_receipt_json()
    words, boxes = _row([("Widget", 60, 100), ("10.00", 700, 100)])
    populated = ri.build_receipt_json(words, boxes, ["O", "O"])
    assert set(empty) == set(populated), set(empty) ^ set(populated)
    # keys downstream consumers rely on
    for key in ("store_name", "date", "line_items", "grand_total",
                "vendor", "total", "truncated"):
        assert key in populated


def test_truncated_flag_defaults_false_and_propagates():
    words, boxes = _row([("Widget", 60, 100), ("10.00", 700, 100)])
    assert ri.build_receipt_json(words, boxes, ["O", "O"])["truncated"] is False
    assert ri.build_receipt_json(words, boxes, ["O", "O"], truncated=True)["truncated"] is True


# ---------------------------------------------------------------------------
# B5 — summary rows must not become line items
# ---------------------------------------------------------------------------
def _audit_receipt():
    """The audit's failure case: 2 products + Sub Total / PB1 (10%) / Total."""
    spec = [("Nasi", 60, 120), ("Goreng", 160, 120), ("50.000", 700, 120),
            ("Es", 60, 200), ("Teh", 120, 200), ("5.000", 700, 200),
            ("Sub", 60, 400), ("Total", 130, 400), ("55.000", 700, 400),
            ("PB1", 60, 460), ("(10%)", 130, 460), ("5.500", 700, 460),
            ("Total", 60, 520), ("60.500", 700, 520)]
    words, boxes = _row(spec)
    labels = ["O"] * len(words)
    labels[6:9] = ["B-SUBTOTAL", "I-SUBTOTAL", "I-SUBTOTAL"]
    labels[9:12] = ["B-TAX", "I-TAX", "I-TAX"]
    labels[12:14] = ["B-GRAND_TOTAL", "I-GRAND_TOTAL"]
    return words, boxes, labels


def test_summary_rows_excluded_from_line_items():
    words, boxes, labels = _audit_receipt()
    result = ri.build_receipt_json(words, boxes, labels)
    names = " ".join(i["product_name"].lower() for i in result["line_items"])
    assert "sub" not in names and "pb1" not in names and "total" not in names, names
    assert len(result["line_items"]) == 2, result["line_items"]


def test_grand_total_comes_from_model_label_not_row_sum():
    """Without the fix, summing leaked summary rows inflated the total."""
    words, boxes, labels = _audit_receipt()
    result = ri.build_receipt_json(words, boxes, labels)
    assert result["grand_total"] == 60500.0, result["grand_total"]
    assert result["subtotal"] == 55000.0
    assert result["tax"] == 5500.0


def test_phrase_blocklist_catches_multiword_summary_rows():
    """Without model labels, 'Sub Total' / 'Total' must still be rejected.

    The single-token _SKIP_ROW_WORDS list could not do this: it holds
    "subtotal" as one word, but OCR emits "Sub" + "Total" as two, so neither
    token matched and the row was accepted as a product. That gap is what let
    the 145,455 bug ship. _SKIP_ROW_PHRASES matches the whole row instead.
    """
    words, boxes, _ = _audit_receipt()
    items = ri._extract_line_items_spatial(words, boxes, None)
    names = [i["product_name"].lower() for i in items]
    assert "sub total" not in names, names
    assert "total" not in names, names


def test_locale_tax_codes_need_the_model_not_the_blocklist():
    """Documents the boundary between the two mechanisms.

    "PB1 (10%)" is an Indonesian service-tax code. No keyword list can
    enumerate every locale's tax labels, so the heuristic path still accepts it
    — while the learned SUBTOTAL/TAX/GRAND_TOTAL labels reject it outright.
    This is the concrete argument for training on CORD rather than extending
    the blocklist further.
    """
    words, boxes, labels = _audit_receipt()

    # No labels: the tax row leaks through.
    heuristic_only = ri._extract_line_items_spatial(words, boxes, None)
    assert any("pb1" in i["product_name"].lower() for i in heuristic_only)

    # With model labels: rejected.
    with_model = ri._extract_line_items_spatial(words, boxes, labels)
    assert not any("pb1" in i["product_name"].lower() for i in with_model)


# ---------------------------------------------------------------------------
# T-2 — augmentation must be fresh per epoch, yet reproducible per run
# ---------------------------------------------------------------------------
def _aug_hash(rng):
    tokens = ["NASI", "GORENG", "50.000", "ES", "TEH", "5.000"]
    boxes = [[10, i * 20, 60, i * 20 + 15] for i in range(len(tokens))]
    t, b = augment_tokens_and_boxes(tokens, boxes, bbox_jitter=5,
                                    text_noise_prob=0.5, rng=rng)
    return hashlib.md5((str(t) + str(b)).encode()).hexdigest()


def test_augmentation_differs_across_epochs():
    """A single never-reset RNG (what with_transform uses) advances per epoch."""
    rng = random.Random(42)
    epochs = [_aug_hash(rng) for _ in range(3)]
    assert len(set(epochs)) == 3, "augmentation repeated identically across epochs"


def test_augmentation_reproducible_across_runs():
    """Same seed + same access order (num_workers=0) => same sequence."""
    assert [_aug_hash(random.Random(42))] == [_aug_hash(random.Random(42))]


def test_reseeding_each_epoch_would_repeat():
    """Documents the old map()-cached behaviour this replaced."""
    old = [_aug_hash(random.Random(42)) for _ in range(3)]
    assert len(set(old)) == 1


# ---------------------------------------------------------------------------
# T-4 — empty-split merge guard
# ---------------------------------------------------------------------------
def test_merge_split_handles_empty_sides():
    from datasets import Dataset
    empty = Dataset.from_list([])
    full = Dataset.from_list([{"a": 1}, {"a": 2}])
    assert len(_merge_split(empty, full)) == 2
    assert len(_merge_split(full, empty)) == 2
    assert len(_merge_split(full, full)) == 4
    assert len(_merge_split(empty, empty)) == 0


# ---------------------------------------------------------------------------
# B2 — category mapping must not collapse distinct fields
# ---------------------------------------------------------------------------
def test_cord_category_mapping_separates_line_items_from_summary():
    from dataset_prep import _map_category_to_entity as m
    assert m("menu.price") == "ITEM_TOTAL"
    assert m("sub_total.subtotal_price") == "SUBTOTAL"
    assert m("sub_total.tax_price") == "TAX"
    assert m("total.total_price") == "GRAND_TOTAL"
    assert m("total.cashprice") == "CASH"
    assert m("total.changeprice") == "CHANGE"
    # all six used to collapse to TOTAL_PRICE
    assert len({m(c) for c in ("menu.price", "sub_total.subtotal_price",
                               "sub_total.tax_price", "total.total_price",
                               "total.cashprice", "total.changeprice")}) == 6


def test_void_menu_is_not_a_product():
    from dataset_prep import _map_category_to_entity as m
    assert m("void_menu.nm") == "O"
    assert m("void_menu.price") == "O"
    assert m("menu.nm") == "PRODUCT_NAME"


# ---------------------------------------------------------------------------
# Standalone runner (no pytest required)
# ---------------------------------------------------------------------------
def _main() -> int:
    logging.disable(logging.CRITICAL)
    tests = [(n, o) for n, o in sorted(globals().items())
             if n.startswith("test_") and callable(o)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
