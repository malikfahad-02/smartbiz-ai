"""
unit_constants.py — Canonical Unit of Measure (UOM) definitions for SmartBiz AI.

All valid units are defined here. Backend validation, frontend dropdowns,
and AI system prompt all import from or reference this file.
"""

# ── Canonical unit list ─────────────────────────────────────────────────────
# Ordered by frequency of use in Pakistani SME manufacturing context.
# The default unit "pcs" covers discrete items (phones, chairs, bottles, etc.)

VALID_UNITS: list[str] = [
    "pcs",    # pieces — default for discrete items
    "kg",     # kilograms — flour, sugar, steel, fabric by weight
    "g",      # grams — small quantities
    "ton",    # metric ton (1000 kg) — bulk raw materials
    "m",      # meters — fabric, wire, cable, pipe, rod
    "m²",     # square meters — fabric area, sheet material, glass
    "m³",     # cubic meters — sand, gravel, liquid tanks
    "L",      # liters — milk, oil, paint, chemicals
    "mL",     # milliliters — small liquid quantities
    "gal",    # gallons — paint, fuel
    "ft",     # feet — lumber, pipe in imperial
    "inch",   # inches — small hardware
    "box",    # box — packaged goods
    "pack",   # pack — multi-item packaging
    "dozen",  # dozen (12 units)
    "pair",   # pair (2 units) — shoes, gloves
    "roll",   # roll — fabric, wire, cable
    "sheet",  # sheet — metal sheet, plywood
    "bag",    # bag — cement, rice, flour
    "bundle", # bundle — rods, wires
]

DEFAULT_UNIT: str = "pcs"

# ── Unit display labels (for frontend dropdowns) ───────────────────────────
UNIT_LABELS: dict[str, str] = {
    "pcs":    "pcs — Pieces",
    "kg":     "kg — Kilograms",
    "g":      "g — Grams",
    "ton":    "ton — Metric Ton (1000 kg)",
    "m":      "m — Meters",
    "m²":     "m² — Square Meters",
    "m³":     "m³ — Cubic Meters",
    "L":      "L — Liters",
    "mL":     "mL — Milliliters",
    "gal":    "gal — Gallons",
    "ft":     "ft — Feet",
    "inch":   "inch — Inches",
    "box":    "box — Box",
    "pack":   "pack — Pack",
    "dozen":  "dozen — Dozen (12 units)",
    "pair":   "pair — Pair (2 units)",
    "roll":   "roll — Roll",
    "sheet":  "sheet — Sheet",
    "bag":    "bag — Bag",
    "bundle": "bundle — Bundle",
}

# ── Unit categories (for grouping in frontend) ────────────────────────────
UNIT_GROUPS: dict[str, list[str]] = {
    "Count":   ["pcs", "dozen", "pair", "box", "pack", "bundle"],
    "Weight":  ["g", "kg", "ton", "bag"],
    "Length":  ["m", "ft", "inch", "roll"],
    "Area":    ["m²", "sheet"],
    "Volume":  ["mL", "L", "gal", "m³"],
}


# ── Validation helper ────────────────────────────────────────────────────────
def is_valid_unit(unit: str) -> bool:
    """Returns True if the unit string is in the canonical list."""
    return unit in VALID_UNITS


def normalize_unit(unit: str) -> str:
    """
    Normalize common user inputs to canonical unit names.
    Case-insensitive, handles common aliases.
    Returns the canonical name, or the input unchanged if no match.
    """
    _ALIASES: dict[str, str] = {
        # Weight
        "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
        "gram": "g", "grams": "g",
        "tonne": "ton", "tonnes": "ton", "metric ton": "ton",
        # Length
        "meter": "m", "meters": "m", "metre": "m", "metres": "m",
        "feet": "ft", "foot": "ft",
        "inches": "inch",
        # Area
        "square meter": "m²", "square meters": "m²", "sq m": "m²",
        "sqm": "m²", "m2": "m²",
        # Volume
        "liter": "L", "liters": "L", "litre": "L", "litres": "L",
        "milliliter": "mL", "milliliters": "mL", "ml": "mL",
        "gallon": "gal", "gallons": "gal",
        # Count
        "piece": "pcs", "pieces": "pcs", "unit": "pcs", "units": "pcs",
        "nos": "pcs", "no": "pcs", "number": "pcs",
        "cubic meter": "m³", "cubic meters": "m³", "m3": "m³",
    }
    return _ALIASES.get(unit.lower().strip(), unit)
