import { useState, useEffect, useMemo, useCallback } from 'react';
import toast from 'react-hot-toast';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend,
} from 'recharts';
import { HiOutlineArrowDownTray, HiOutlinePrinter, HiOutlineArrowPath } from 'react-icons/hi2';
import { getProfitReport } from '@/services/api';

const fmt = (n) => `Rs. ${Number(n || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;

function isoDate(d) { return d.toISOString().slice(0, 10); }
function rangeFor(preset) {
  const now = new Date();
  if (preset === 'week') {
    const day = (now.getDay() + 6) % 7; // Monday=0
    const from = new Date(now); from.setDate(now.getDate() - day);
    return { from: isoDate(from), to: isoDate(now) };
  }
  if (preset === 'month') {
    const from = new Date(now.getFullYear(), now.getMonth(), 1);
    return { from: isoDate(from), to: isoDate(now) };
  }
  return { from: '', to: '' };
}

function marginColor(m) {
  if (m > 30) return '#4ade80';
  if (m >= 10) return '#fbbf24';
  return '#f87171';
}

export default function ProfitReportPage() {
  const [preset, setPreset] = useState('month');
  const [custom, setCustom] = useState({ from: '', to: '' });
  const [data, setData] = useState({ rows: [], totals: { revenue: 0, cost: 0, profit: 0, count: 0 } });
  const [loading, setLoading] = useState(true);

  const { from, to } = preset === 'custom' ? custom : rangeFor(preset);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await getProfitReport(from, to);
      if (res.success && res.data) setData(res.data);
      else toast.error(res.error || 'Failed to load profit report');
    } catch {
      toast.error('Network error while loading profit report');
    } finally {
      setLoading(false);
    }
  }, [from, to]);

  useEffect(() => { load(); }, [load]);

  const totals = data.totals || { revenue: 0, cost: 0, profit: 0, count: 0 };
  const avgMargin = totals.revenue > 0 ? (totals.profit / totals.revenue) * 100 : 0;

  // Group Revenue/COGS/Profit by day for the chart.
  const chartData = useMemo(() => {
    const byDay = {};
    for (const r of data.rows || []) {
      const day = (r.sale_date || '').slice(0, 10) || '—';
      const b = byDay[day] || (byDay[day] = { day, Revenue: 0, COGS: 0, Profit: 0 });
      b.Revenue += Number(r.revenue || 0);
      b.COGS += Number(r.cost_price || 0) * Number(r.quantity_sold || 0);
      b.Profit += Number(r.profit_amount || 0);
    }
    return Object.values(byDay).sort((a, b) => a.day.localeCompare(b.day));
  }, [data.rows]);

  const exportCsv = () => {
    const head = ['Date', 'Product', 'Qty', 'Revenue', 'Cost Price', 'Gross Profit', 'Margin %'];
    const lines = [head.join(',')];
    for (const r of data.rows || []) {
      const revenue = Number(r.revenue || 0);
      const margin = revenue > 0 ? (Number(r.profit_amount || 0) / revenue) * 100 : 0;
      lines.push([
        (r.sale_date || '').slice(0, 10), `"${(r.item_name || '').replace(/"/g, '""')}"`,
        r.quantity_sold, revenue.toFixed(2), Number(r.cost_price || 0).toFixed(2),
        Number(r.profit_amount || 0).toFixed(2), margin.toFixed(1),
      ].join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `profit-report-${from || 'all'}_${to || 'all'}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const kpi = (label, value, color) => (
    <div style={{ flex: 1, minWidth: 160, background: '#16162a', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, padding: '14px 16px' }}>
      <div style={{ color: '#888780', fontSize: 12, marginBottom: 6 }}>{label}</div>
      <div style={{ fontSize: '1.35rem', fontWeight: 700, color: color || '#e0dff5' }}>{value}</div>
    </div>
  );

  const btn = (active) => ({
    padding: '6px 14px', borderRadius: 8, cursor: 'pointer', fontSize: 13,
    background: active ? '#534AB7' : 'transparent',
    border: `1px solid ${active ? '#534AB7' : 'rgba(255,255,255,0.15)'}`,
    color: active ? '#fff' : '#b9b8cf',
  });

  return (
    <div className="fade-in" style={{ padding: '4px 2px', color: '#e0dff5' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 16 }}>
        <h1 style={{ fontSize: '1.4rem', fontWeight: 700, margin: 0 }}>Profit Report</h1>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <button style={btn(preset === 'week')} onClick={() => setPreset('week')}>This Week</button>
          <button style={btn(preset === 'month')} onClick={() => setPreset('month')}>This Month</button>
          <button style={btn(preset === 'custom')} onClick={() => setPreset('custom')}>Custom</button>
          {preset === 'custom' && (
            <>
              <input type="date" value={custom.from} onChange={(e) => setCustom((p) => ({ ...p, from: e.target.value }))}
                style={{ background: '#16162a', border: '1px solid rgba(255,255,255,0.15)', borderRadius: 8, color: '#e0dff5', height: 34, padding: '0 8px' }} />
              <span style={{ color: '#888780' }}>→</span>
              <input type="date" value={custom.to} onChange={(e) => setCustom((p) => ({ ...p, to: e.target.value }))}
                style={{ background: '#16162a', border: '1px solid rgba(255,255,255,0.15)', borderRadius: 8, color: '#e0dff5', height: 34, padding: '0 8px' }} />
            </>
          )}
          <button style={btn(false)} onClick={load} title="Refresh"><HiOutlineArrowPath /></button>
          <button style={btn(false)} onClick={exportCsv} title="Export CSV"><HiOutlineArrowDownTray /> CSV</button>
          <button style={btn(false)} onClick={() => window.print()} title="Print / Save PDF"><HiOutlinePrinter /> Print</button>
        </div>
      </div>

      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 16 }}>
        {kpi('Total Revenue', fmt(totals.revenue))}
        {kpi('Total COGS', fmt(totals.cost), '#fbbf24')}
        {kpi('Gross Profit', fmt(totals.profit), totals.profit >= 0 ? '#4ade80' : '#f87171')}
        {kpi('Avg Margin', `${avgMargin.toFixed(1)}%`, marginColor(avgMargin))}
      </div>

      {chartData.length > 0 && (
        <div style={{ background: '#16162a', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, padding: 16, marginBottom: 16, height: 300 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="day" stroke="#888780" fontSize={12} />
              <YAxis stroke="#888780" fontSize={12} />
              <Tooltip contentStyle={{ background: '#0D0D1A', border: '1px solid rgba(255,255,255,0.15)', borderRadius: 8, color: '#e0dff5' }} />
              <Legend />
              <Bar dataKey="Revenue" fill="#534AB7" radius={[3, 3, 0, 0]} />
              <Bar dataKey="COGS" fill="#fbbf24" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Profit" fill="#4ade80" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <div style={{ background: '#16162a', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, overflow: 'hidden' }}>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
            <thead>
              <tr style={{ color: '#888780' }}>
                {['Date', 'Product', 'Qty', 'Revenue', 'Cost Price', 'Gross Profit', 'Margin %'].map((h, i) => (
                  <th key={h} style={{ textAlign: i >= 2 ? 'right' : 'left', padding: '10px 12px', borderBottom: '1px solid rgba(255,255,255,0.08)', fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr><td colSpan={7} style={{ padding: 24, textAlign: 'center', color: '#888780' }}>Loading…</td></tr>
              ) : (data.rows || []).length === 0 ? (
                <tr><td colSpan={7} style={{ padding: 24, textAlign: 'center', color: '#888780' }}>No sales in this range.</td></tr>
              ) : (
                data.rows.map((r) => {
                  const revenue = Number(r.revenue || 0);
                  const margin = revenue > 0 ? (Number(r.profit_amount || 0) / revenue) * 100 : 0;
                  return (
                    <tr key={r.sale_id}>
                      <td style={{ padding: '8px 12px', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{(r.sale_date || '').slice(0, 10)}</td>
                      <td style={{ padding: '8px 12px', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{r.item_name}</td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{r.quantity_sold} {r.unit_of_measure || 'pcs'}</td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{fmt(revenue)}</td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{fmt(r.cost_price)}</td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>{fmt(r.profit_amount)}</td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.05)', color: marginColor(margin), fontWeight: 700 }}>{margin.toFixed(1)}%</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
