-- ============================================================================
-- migrate_raw_materials.sql  —  ONE-TIME, MANUALLY-RUN data migration
-- ============================================================================
-- Moves any inventory_items rows that are referenced as a raw_material_sku in
-- bom_items OUT of inventory_items and INTO the new raw_materials table.
--
-- Run the steps ONE AT A TIME in psql, in order. DO NOT run the whole file at
-- once — there is a deliberate manual verification checkpoint between Step 1
-- (copy) and Step 3 (delete). The DELETE is irreversible; only run it after you
-- have confirmed Step 1 copied the expected rows.
--
-- Prerequisites:
--   * The raw_materials table must already exist (created by init_db() on app
--     startup, or `python -c "from database_agent import init_db; init_db()"`).
--   * bom_items.raw_material_sku is an unconstrained string column (no FK), so no
--     constraint changes are needed — only the data is moved.
--
-- The three raw-material-only columns (supplier, lead_time_days, material_grade)
-- are intentionally NOT populated here — they default to NULL and are editable
-- later via the Raw Materials page / chat.
--
-- Connect:  psql "postgresql://postgres:1234@localhost:5432/smartbiz_ai"
-- ============================================================================


-- ── STEP 1 — Copy matching rows into raw_materials ──────────────────────────
-- Safe to re-run only if Step 3 has NOT yet deleted the source rows. If you need
-- to re-run after a partial attempt, clear raw_materials first (TRUNCATE) only if
-- it holds nothing you want to keep.
INSERT INTO raw_materials (item_name, sku, quantity, unit_cost,
                           reorder_level, batch_number, expiry_date, created_at)
SELECT item_name, sku, quantity, unit_cost, reorder_level,
       batch_number, expiry_date, created_at
FROM inventory_items
WHERE sku IN (SELECT DISTINCT raw_material_sku FROM bom_items);


-- ── STEP 2 — VERIFICATION CHECKPOINT (run these, eyeball the numbers) ───────
-- The number of distinct raw-material SKUs referenced by BOMs:
SELECT COUNT(DISTINCT raw_material_sku) AS bom_raw_skus FROM bom_items;

-- The rows now sitting in raw_materials (should cover all of the above SKUs;
-- may be higher if a SKU had multiple batch rows in inventory_items):
SELECT COUNT(*) AS raw_material_rows FROM raw_materials;

-- Exactly which SKUs will be removed from inventory_items in Step 3 — review this
-- list and confirm none of them are also legitimately sold as finished goods:
SELECT DISTINCT sku, item_name
FROM inventory_items
WHERE sku IN (SELECT DISTINCT raw_material_sku FROM bom_items)
ORDER BY sku;

-- >>> STOP HERE. Only proceed to Step 3 once the counts above look correct. <<<


-- ── STEP 3 — Remove the moved rows from inventory_items (IRREVERSIBLE) ───────
-- Run ONLY after Step 2 confirmed the copy is correct.
DELETE FROM inventory_items
WHERE sku IN (SELECT DISTINCT raw_material_sku FROM bom_items);


-- ── STEP 4 — Post-migration sanity check ────────────────────────────────────
-- No SKU should now appear in BOTH tables:
SELECT i.sku
FROM inventory_items i
JOIN raw_materials r ON r.sku = i.sku;          -- expect 0 rows

SELECT COUNT(*) AS inventory_rows  FROM inventory_items;
SELECT COUNT(*) AS raw_material_rows FROM raw_materials;
