import { useState, useEffect } from 'react';
import { fetchUnits } from '@/services/api';

/**
 * UnitSelect — reusable unit-of-measure dropdown.
 *
 * Fetches the canonical unit list once (module-level cache, shared across all
 * instances) from GET /api/units via the `fetchUnits` helper (which uses the
 * configured API_BASE, NOT a relative path). Options are grouped by category
 * with <optgroup>. Matches the app's dark theme.
 */

// Module-level cache — fetched once, shared across all instances.
let _unitsCache = null;
let _unitsFetching = false;
const _unitsCallbacks = [];

// Hardcoded fallback if the API is unreachable (mirrors unit_constants.py).
const _FALLBACK = {
  groups: {
    Count: ['pcs', 'dozen', 'pair', 'box', 'pack', 'bundle'],
    Weight: ['g', 'kg', 'ton', 'bag'],
    Length: ['m', 'ft', 'inch', 'roll'],
    Area: ['m²', 'sheet'],
    Volume: ['mL', 'L', 'gal', 'm³'],
  },
  labels: {
    pcs: 'pcs — Pieces', kg: 'kg — Kilograms', g: 'g — Grams',
    ton: 'ton — Metric Ton', m: 'm — Meters', 'm²': 'm² — Square Meters',
    'm³': 'm³ — Cubic Meters', L: 'L — Liters', mL: 'mL — Milliliters',
    gal: 'gal — Gallons', ft: 'ft — Feet', inch: 'inch — Inches',
    box: 'box — Box', pack: 'pack — Pack', dozen: 'dozen — Dozen',
    pair: 'pair — Pair', roll: 'roll — Roll', sheet: 'sheet — Sheet',
    bag: 'bag — Bag', bundle: 'bundle — Bundle',
  },
  default: 'pcs',
};

function loadUnits() {
  if (_unitsCache) return Promise.resolve(_unitsCache);
  if (_unitsFetching) {
    return new Promise((resolve) => _unitsCallbacks.push(resolve));
  }
  _unitsFetching = true;
  return fetchUnits()
    .then((data) => {
      _unitsCache = data && data.groups ? data : _FALLBACK;
      _unitsFetching = false;
      _unitsCallbacks.forEach((cb) => cb(_unitsCache));
      _unitsCallbacks.length = 0;
      return _unitsCache;
    })
    .catch(() => {
      _unitsFetching = false;
      _unitsCallbacks.forEach((cb) => cb(_FALLBACK));
      _unitsCallbacks.length = 0;
      return _FALLBACK;
    });
}

export default function UnitSelect({
  value = 'pcs',
  onChange,
  disabled = false,
  className = '',
  required = false,
  label = 'Unit',
  showLabel = true,
}) {
  const [unitsData, setUnitsData] = useState(_unitsCache);

  useEffect(() => {
    let alive = true;
    loadUnits().then((d) => { if (alive) setUnitsData(d); });
    return () => { alive = false; };
  }, []);

  const style = {
    background: '#16162a',
    border: '1px solid rgba(255,255,255,0.1)',
    borderRadius: '8px',
    color: '#e0dff5',
    fontSize: '14px',
    height: '38px',
    padding: '0 12px',
    width: '100%',
    cursor: disabled ? 'not-allowed' : 'pointer',
    opacity: disabled ? 0.6 : 1,
    outline: 'none',
  };

  if (!unitsData) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        {showLabel && <label style={{ fontSize: 12, color: '#888780' }}>{label}</label>}
        <select style={style} value={value} disabled onChange={() => {}}>
          <option value="pcs">pcs — Pieces</option>
        </select>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      {showLabel && (
        <label style={{ fontSize: 12, color: '#888780', fontWeight: 500 }}>
          {label}{required && <span style={{ color: '#F09595' }}> *</span>}
        </label>
      )}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        required={required}
        className={className}
        style={style}
        onFocus={(e) => { e.target.style.border = '1px solid #534AB7'; }}
        onBlur={(e) => { e.target.style.border = '1px solid rgba(255,255,255,0.1)'; }}
      >
        {Object.entries(unitsData.groups).map(([group, units]) => (
          <optgroup key={group} label={group}>
            {units.map((u) => (
              <option key={u} value={u}>
                {(unitsData.labels && unitsData.labels[u]) || u}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  );
}
