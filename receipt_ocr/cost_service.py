"""
cost_service.py — Product costing and selling price calculation for SmartBiz AI.

Called by production_service.py when a batch is marked FINISHED.
Computes cost breakdown using ProductCostConfig + BOM material costs,
sets selling_price on inventory_items, and writes BatchCostBreakdown audit record.
"""

from __future__ import annotations
import logging
from datetime import datetime
from typing import Optional
from sqlmodel import Session, select
from database_agent import (
    UniversalCostConfig, ProductCostConfig, BatchCostBreakdown, BOMItem,
    RawMaterial, InventoryItem, ProductionBatch, local_now,
)

logger = logging.getLogger(__name__)

_COST_FIELDS = (
    "direct_labor_per_unit", "moh_per_unit", "sga_per_unit",
    "logistics_per_unit", "target_margin_pct", "fixed_selling_price",
)


def get_effective_cost_config(
    product_sku: str,
    product_name: str,
    batch_id: Optional[int],
    session: Session,
) -> dict:
    """Resolve the cost config for a product/batch by priority:
      1. Batch-level override (ProductCostConfig with this batch_id)
      2. Product-level config (ProductCostConfig with batch_id IS NULL)
      3. Universal default (UniversalCostConfig row, config_id=1)

    Returns a plain dict of all cost fields plus ``source``
    ("universal" | "product" | "batch").
    """
    universal = session.exec(
        select(UniversalCostConfig).where(UniversalCostConfig.config_id == 1)
    ).first()

    resolved = {
        "direct_labor_per_unit": 0.0,
        "moh_per_unit": 0.0,
        "sga_per_unit": 0.0,
        "logistics_per_unit": 0.0,
        "target_margin_pct": 30.0,
        "fixed_selling_price": None,
        "source": "universal",
    }
    if universal:
        resolved.update({
            "direct_labor_per_unit": universal.direct_labor_per_unit,
            "moh_per_unit":          universal.moh_per_unit,
            "sga_per_unit":          universal.sga_per_unit,
            "logistics_per_unit":    universal.logistics_per_unit,
            "target_margin_pct":     universal.target_margin_pct,
        })

    # Product-level override (batch_id IS NULL) applied first, then batch-level on top.
    product_cfg = session.exec(
        select(ProductCostConfig)
        .where(ProductCostConfig.product_sku == product_sku)
        .where(ProductCostConfig.batch_id == None)  # noqa: E711
    ).first()
    if product_cfg:
        _merge_config(resolved, product_cfg, "product")

    if batch_id:
        batch_cfg = session.exec(
            select(ProductCostConfig)
            .where(ProductCostConfig.product_sku == product_sku)
            .where(ProductCostConfig.batch_id == batch_id)
        ).first()
        if batch_cfg:
            _merge_config(resolved, batch_cfg, "batch")

    return resolved


def _merge_config(base: dict, cfg: ProductCostConfig, source: str) -> None:
    """Override base dict with non-None values from a ProductCostConfig row."""
    for field in _COST_FIELDS:
        val = getattr(cfg, field, None)
        if val is not None:
            base[field] = val
    base["source"] = source


def save_batch_cost_override(
    batch_id: int,
    product_sku: str,
    product_name: str,
    override: dict,
    session: Session,
) -> Optional[ProductCostConfig]:
    """Persist a batch-level cost override as a ProductCostConfig row (batch_id set).
    Only the recognised numeric fields are stored; returns None if nothing to save."""
    clean: dict = {}
    for field in _COST_FIELDS:
        val = override.get(field)
        if val is None or val == "":
            continue
        try:
            clean[field] = float(val)
        except (TypeError, ValueError):
            continue
    if not clean:
        return None

    cfg = ProductCostConfig(
        product_sku=product_sku,
        product_name=product_name or product_sku,
        batch_id=batch_id,
        **clean,
    )
    session.add(cfg)
    session.flush()
    logger.info(
        "cost_service: saved batch-level cost override for SKU=%s batch=%d (%s)",
        product_sku, batch_id, ", ".join(clean.keys()),
    )
    return cfg


def get_or_create_cost_config(
    product_sku: str,
    product_name: str,
    session: Session,
) -> ProductCostConfig:
    """Return the cost config for a product, creating a default one if none exists."""
    config = session.exec(
        select(ProductCostConfig)
        .where(ProductCostConfig.product_sku == product_sku)
        .where(ProductCostConfig.batch_id == None)  # noqa: E711 — product-level row only
    ).first()

    if config is None:
        config = ProductCostConfig(
            product_sku=product_sku,
            product_name=product_name,
            direct_labor_per_unit=0.0,
            moh_per_unit=0.0,
            sga_per_unit=0.0,
            logistics_per_unit=0.0,
            target_margin_pct=30.0,
            fixed_selling_price=None,
        )
        session.add(config)
        session.flush()
        logger.info(
            "cost_service: created default ProductCostConfig for SKU=%s", product_sku
        )

    return config


def upsert_cost_config(data: dict, session: Session) -> ProductCostConfig:
    """Create or update the cost config for a product SKU from a request body.

    Recognised keys: product_sku (required), product_name, direct_labor_per_unit,
    moh_per_unit, sga_per_unit, logistics_per_unit, target_margin_pct,
    fixed_selling_price. Missing keys leave the existing value unchanged (on update)
    or fall back to the model default (on create).
    """
    product_sku = (data.get("product_sku") or "").strip()
    if not product_sku:
        raise ValueError("product_sku is required")

    config = session.exec(
        select(ProductCostConfig)
        .where(ProductCostConfig.product_sku == product_sku)
        .where(ProductCostConfig.batch_id == None)  # noqa: E711 — product-level row only
    ).first()

    def _num(key, current):
        val = data.get(key)
        if val is None:
            return current
        try:
            return float(val)
        except (TypeError, ValueError):
            return current

    if config is None:
        config = ProductCostConfig(
            product_sku=product_sku,
            product_name=(data.get("product_name") or product_sku),
            direct_labor_per_unit=_num("direct_labor_per_unit", 0.0),
            moh_per_unit=_num("moh_per_unit", 0.0),
            sga_per_unit=_num("sga_per_unit", 0.0),
            logistics_per_unit=_num("logistics_per_unit", 0.0),
            target_margin_pct=_num("target_margin_pct", 30.0),
            fixed_selling_price=(
                _num("fixed_selling_price", None)
                if data.get("fixed_selling_price") is not None else None
            ),
        )
    else:
        if data.get("product_name"):
            config.product_name = data["product_name"]
        config.direct_labor_per_unit = _num("direct_labor_per_unit", config.direct_labor_per_unit)
        config.moh_per_unit = _num("moh_per_unit", config.moh_per_unit)
        config.sga_per_unit = _num("sga_per_unit", config.sga_per_unit)
        config.logistics_per_unit = _num("logistics_per_unit", config.logistics_per_unit)
        config.target_margin_pct = _num("target_margin_pct", config.target_margin_pct)
        if "fixed_selling_price" in data:
            fsp = data.get("fixed_selling_price")
            config.fixed_selling_price = _num("fixed_selling_price", config.fixed_selling_price) if fsp is not None else None
        config.updated_at = local_now()

    session.add(config)
    session.flush()
    logger.info("cost_service: upserted ProductCostConfig for SKU=%s", product_sku)
    return config


def compute_direct_material_cost(
    product_sku: str,
    session: Session,
) -> float:
    """
    Calculate the direct material cost per finished unit using BOM.

    For each BOM line: qty_per_unit * avg_unit_cost of raw_material_sku.
    Returns 0.0 if no BOM defined.
    """
    bom_items = session.exec(
        select(BOMItem)
        .where(BOMItem.finished_product_sku == product_sku)
    ).all()

    if not bom_items:
        logger.warning(
            "cost_service: no BOM items found for SKU=%s — DM cost = 0", product_sku
        )
        return 0.0

    total_dm_cost = 0.0
    for bom in bom_items:
        # Get average unit_cost for this raw material
        raw_batches = session.exec(
            select(RawMaterial)
            .where(RawMaterial.sku == bom.raw_material_sku)
            .where(RawMaterial.quantity > 0)
        ).all()

        if not raw_batches:
            logger.warning(
                "cost_service: raw material SKU=%s not found — skipping DM cost",
                bom.raw_material_sku,
            )
            continue

        avg_cost = sum(r.unit_cost for r in raw_batches) / len(raw_batches)
        total_dm_cost += bom.quantity_per_unit * avg_cost

    return round(total_dm_cost, 4)


def compute_and_apply_batch_cost(
    batch: ProductionBatch,
    session: Session,
) -> dict:
    """
    Called when a batch status changes to FINISHED.

    1. Get ProductCostConfig (create default if missing)
    2. Compute direct material cost from BOM
    3. Total cost per unit = DM + DL + MOH + SG&A + Logistics
    4. Selling price = total_cost * (1 + margin%) OR fixed_selling_price
    5. Update all inventory_items rows for this product SKU
    6. Write BatchCostBreakdown audit record
    7. Return summary dict

    Returns a dict with all computed values for the HITL preview card.
    """
    # Resolve config by priority: batch override → product config → universal default.
    config = get_effective_cost_config(
        batch.product_sku, batch.product_name, batch.batch_id, session
    )

    # Step 2: Compute DM cost
    dm_cost_per_unit = compute_direct_material_cost(batch.product_sku, session)

    # Step 3: Total cost per unit
    total_cost_per_unit = round(
        dm_cost_per_unit
        + config["direct_labor_per_unit"]
        + config["moh_per_unit"]
        + config["sga_per_unit"]
        + config["logistics_per_unit"],
        4,
    )

    # Step 4: Selling price
    if config.get("fixed_selling_price") and config["fixed_selling_price"] > 0:
        selling_price = config["fixed_selling_price"]
    else:
        selling_price = round(
            total_cost_per_unit * (1 + config["target_margin_pct"] / 100), 2
        )

    profit_margin_pct = (
        round(((selling_price - total_cost_per_unit) / selling_price) * 100, 2)
        if selling_price > 0
        else 0.0
    )

    total_batch_cost = round(total_cost_per_unit * batch.quantity_to_produce, 2)

    # Step 5: Update inventory_items for this product SKU
    inventory_rows = session.exec(
        select(InventoryItem)
        .where(InventoryItem.sku == batch.product_sku)
    ).all()

    for item in inventory_rows:
        item.cost_of_goods_sold = total_cost_per_unit
        item.selling_price = selling_price
        item.profit_margin_pct = profit_margin_pct
        session.add(item)

    # Step 6: Write audit record
    breakdown = BatchCostBreakdown(
        batch_id=batch.batch_id,
        product_sku=batch.product_sku,
        product_name=batch.product_name,
        quantity_produced=batch.quantity_to_produce,
        direct_material_cost_per_unit=dm_cost_per_unit,
        direct_labor_per_unit=config["direct_labor_per_unit"],
        moh_per_unit=config["moh_per_unit"],
        sga_per_unit=config["sga_per_unit"],
        logistics_per_unit=config["logistics_per_unit"],
        total_cost_per_unit=total_cost_per_unit,
        total_batch_cost=total_batch_cost,
        selling_price_set=selling_price,
        target_margin_pct=config["target_margin_pct"],
        config_source=config["source"],
    )
    session.add(breakdown)
    session.flush()

    logger.info(
        "cost_service: batch %d FINISHED — SKU=%s qty=%d "
        "DM=%.2f DL=%.2f MOH=%.2f SGA=%.2f LOG=%.2f "
        "total=%.2f selling=%.2f margin=%.1f%% source=%s",
        batch.batch_id, batch.product_sku, batch.quantity_to_produce,
        dm_cost_per_unit, config["direct_labor_per_unit"], config["moh_per_unit"],
        config["sga_per_unit"], config["logistics_per_unit"],
        total_cost_per_unit, selling_price, profit_margin_pct, config["source"],
    )

    return {
        "product_sku": batch.product_sku,
        "product_name": batch.product_name,
        "quantity_produced": batch.quantity_to_produce,
        "direct_material_cost_per_unit": dm_cost_per_unit,
        "direct_labor_per_unit": config["direct_labor_per_unit"],
        "moh_per_unit": config["moh_per_unit"],
        "sga_per_unit": config["sga_per_unit"],
        "logistics_per_unit": config["logistics_per_unit"],
        "total_cost_per_unit": total_cost_per_unit,
        "total_batch_cost": total_batch_cost,
        "selling_price": selling_price,
        "profit_margin_pct": profit_margin_pct,
        "config_source": config["source"],
    }
