/**
 * BatchCostBreakdownCard — shows the per-unit + total cost breakdown recorded when a
 * production batch is FINISHED.
 *
 * Accepts either shape:
 *   - the FINISHED response summary (keys: selling_price, profit_margin_pct), or
 *   - a stored BatchCostBreakdown row (keys: selling_price_set, target_margin_pct).
 *
 * Prop: costBreakdown (object | null)
 */

const fmt = (n) => `Rs. ${Number(n || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;

const C = {
  card: {
    background: '#16162a',
    border: '1px solid rgba(255,255,255,0.10)',
    borderRadius: 12,
    padding: '14px 16px',
    color: '#e0dff5',
  },
  title: { fontWeight: 700, fontSize: '0.95rem', marginBottom: 10, color: '#e0dff5' },
  muted: { color: '#888780' },
  table: { width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' },
  th: { textAlign: 'left', padding: '6px 8px', color: '#888780', fontWeight: 600, borderBottom: '1px solid rgba(255,255,255,0.08)' },
  thR: { textAlign: 'right', padding: '6px 8px', color: '#888780', fontWeight: 600, borderBottom: '1px solid rgba(255,255,255,0.08)' },
  td: { padding: '6px 8px', borderBottom: '1px solid rgba(255,255,255,0.05)' },
  tdR: { padding: '6px 8px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)' },
  totalRow: { fontWeight: 700, borderTop: '2px solid rgba(255,255,255,0.15)' },
};

export default function BatchCostBreakdownCard({ costBreakdown }) {
  if (!costBreakdown) return null;
  const b = costBreakdown;

  const qty = Number(b.quantity_produced || 0);
  const dm = Number(b.direct_material_cost_per_unit || 0);
  const dl = Number(b.direct_labor_per_unit || 0);
  const moh = Number(b.moh_per_unit || 0);
  const sga = Number(b.sga_per_unit || 0);
  const log = Number(b.logistics_per_unit || 0);
  const totalUnit = Number(b.total_cost_per_unit || (dm + dl + moh + sga + log));
  const totalBatch = Number(b.total_batch_cost || totalUnit * qty);
  const selling = Number(b.selling_price ?? b.selling_price_set ?? 0);
  const margin = b.profit_margin_pct != null
    ? Number(b.profit_margin_pct)
    : (selling > 0 ? ((selling - totalUnit) / selling) * 100 : 0);

  const rows = [
    ['Direct Materials', dm],
    ['Direct Labor', dl],
    ['Mfg Overhead (MOH)', moh],
    ['SG&A', sga],
    ['Logistics', log],
  ];

  return (
    <div style={C.card}>
      <div style={C.title}>
        Cost Breakdown — {b.product_name || b.product_sku}
        {qty ? <span style={C.muted}> × {qty} units</span> : null}
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table style={C.table}>
          <thead>
            <tr>
              <th style={C.th}>Cost Component</th>
              <th style={C.thR}>Per Unit</th>
              <th style={C.thR}>Total</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, perUnit]) => (
              <tr key={label}>
                <td style={C.td}>{label}</td>
                <td style={C.tdR}>{fmt(perUnit)}</td>
                <td style={C.tdR}>{fmt(perUnit * qty)}</td>
              </tr>
            ))}
            <tr style={C.totalRow}>
              <td style={C.td}>TOTAL COST</td>
              <td style={C.tdR}>{fmt(totalUnit)}</td>
              <td style={C.tdR}>{fmt(totalBatch)}</td>
            </tr>
            <tr>
              <td style={C.td}>Selling Price Set</td>
              <td style={C.tdR}>{fmt(selling)}</td>
              <td style={C.tdR}></td>
            </tr>
            <tr>
              <td style={C.td}>Profit Margin</td>
              <td style={{ ...C.tdR, color: margin >= 30 ? '#4ade80' : margin >= 10 ? '#fbbf24' : '#f87171', fontWeight: 700 }}>
                {margin.toFixed(1)}%
              </td>
              <td style={C.tdR}></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
