/**
 * ExecutiveDashboardPage.jsx — Track D "C-Suite" report.
 * Cross-module KPIs + an AI executive summary. Additive — does NOT touch the
 * existing operational DashboardPage. Recharts styling mirrors DashboardPage.jsx.
 */

import { useState, useEffect, useCallback } from 'react';
import {
  LineChart, Line, PieChart, Pie, Cell, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';
import {
  BarChart2, TrendingUp, Package, Users, ShoppingCart, Star, Truck,
  DollarSign, AlertTriangle, Sparkles, RefreshCw, AlertCircle,
} from 'lucide-react';
import {
  fetchExecutiveKPIs, fetchExecutiveSummary, regenerateExecutiveSummary,
  fetchLaborEfficiencyTrend,
} from '@/services/api';
import { useIsAdmin } from '@/stores/authStore';

// ─── Theme (match the app exactly) ───────────────────────────────────────────
const C = {
  page: '#1a1a2e', card: '#22223a', inner: '#16162a',
  text: '#e0dff5', muted: '#888780', purple: '#534AB7', soft: '#AFA9EC',
  green: '#1D9E75', green2: '#5DCAA5', amber: '#BA7517', amber2: '#EF9F27',
  red: '#A32D2D', red2: '#F09595', border: '0.5px solid rgba(255,255,255,0.07)',
};

const RANGES = [
  { key: 'today', label: 'Today' },
  { key: 'week', label: 'This Week' },
  { key: 'month', label: 'This Month' },
  { key: 'last_month', label: 'Last Month' },
];

const fmtRs = (n) => `Rs. ${Number(n || 0).toLocaleString()}`;

const cardStyle = {
  background: C.card, border: C.border, borderRadius: 12, padding: 18,
};

// ─── Tooltip styled like DashboardPage's chart tooltip ───────────────────────
const ChartTip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: C.card, border: `1px solid ${C.purple}`, borderRadius: 8, padding: '8px 12px' }}>
      <div style={{ color: C.muted, fontSize: 12, marginBottom: 4 }}>{label}</div>
      {payload.map((e, i) => (
        <div key={i} style={{ color: C.text, fontSize: 13 }}>
          {e.name}: {e.value} {e.payload?.units != null ? `(${e.payload.units}u / ${e.payload.present}p)` : ''}
        </div>
      ))}
    </div>
  );
};

export default function ExecutiveDashboardPage() {
  const isAdmin = useIsAdmin();
  const [range, setRange] = useState('week');
  const [kpis, setKpis] = useState(null);
  const [summary, setSummary] = useState(null);   // { summary, from_cache, cached_at, age_hours }
  const [trend, setTrend] = useState([]);
  const [loadingKpis, setLoadingKpis] = useState(true);
  const [loadingSummary, setLoadingSummary] = useState(true);
  const [regenerating, setRegenerating] = useState(false);
  const [error, setError] = useState('');

  const loadKpis = useCallback(async (rk) => {
    setLoadingKpis(true);
    setError('');
    const [kRes, tRes] = await Promise.all([
      fetchExecutiveKPIs(rk),
      fetchLaborEfficiencyTrend(rk),
    ]);
    if (kRes?.success) setKpis(kRes.data);
    else setError(kRes?.error || 'Failed to load KPIs.');
    setTrend(tRes?.success ? (tRes.data.trend || []) : []);
    setLoadingKpis(false);
  }, []);

  const loadSummary = useCallback(async (rk) => {
    setLoadingSummary(true);
    const res = await fetchExecutiveSummary(rk);
    if (res?.success) setSummary(res.data);
    else setSummary({ summary: null, from_cache: false });
    setLoadingSummary(false);
  }, []);

  // KPIs refetch on every range change.
  useEffect(() => { loadKpis(range); }, [range, loadKpis]);
  // The AI summary is range-agnostic (single server-side cache, regenerated only
  // by the daily job / the Regenerate button). Load it ONCE on mount — a range
  // switch must NOT re-fetch or regenerate the summary.
  useEffect(() => { loadSummary('week'); }, [loadSummary]);

  const handleRegenerate = async () => {
    setRegenerating(true);
    const res = await regenerateExecutiveSummary(range);
    if (res?.success) setSummary(res.data);
    setRegenerating(false);
  };

  return (
    <div style={{ padding: 28, color: C.text, background: C.page, minHeight: '100%' }}>
      {/* ── Section 1: Header ───────────────────────────────────────────── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 20 }}>
        <div>
          <h2 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8, fontSize: 22 }}>
            <BarChart2 size={22} color={C.soft} /> Executive Report
          </h2>
          <p style={{ margin: '4px 0 0', color: C.muted, fontSize: 14 }}>Cross-module KPIs and AI insights</p>
        </div>
        <div style={{ display: 'flex', background: C.inner, borderRadius: 8, padding: 3 }}>
          {RANGES.map((r) => (
            <button
              key={r.key}
              onClick={() => setRange(r.key)}
              style={{
                padding: '6px 14px', border: range === r.key ? 'none' : '1px solid rgba(255,255,255,0.1)',
                borderRadius: 6, cursor: 'pointer', fontSize: 13, fontWeight: 600,
                background: range === r.key ? C.purple : 'transparent',
                color: range === r.key ? '#EEEDFE' : C.muted,
              }}
            >
              {r.label}
            </button>
          ))}
        </div>
      </div>

      {/* ── Section 2: AI Summary card ──────────────────────────────────── */}
      <div style={{
        background: 'linear-gradient(135deg, #1e1e38 0%, #22223a 100%)',
        border: `1px solid ${C.purple}`, borderRadius: 12, padding: '20px 24px', marginBottom: 20,
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={16} color={C.purple} />
            <span style={{ color: C.soft, fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 700 }}>
              AI Executive Summary
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            {summary?.cached_at && (
              <span style={{ color: C.muted, fontSize: 12 }}>
                {new Date(summary.cached_at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}
              </span>
            )}
            {isAdmin && (
              <button
                onClick={handleRegenerate}
                disabled={regenerating}
                style={{
                  display: 'inline-flex', alignItems: 'center', gap: 6, padding: '5px 12px',
                  border: C.border, borderRadius: 7, background: 'transparent', color: C.text,
                  cursor: regenerating ? 'not-allowed' : 'pointer', fontSize: 12.5,
                }}
              >
                <RefreshCw size={13} className={regenerating ? 'spin' : ''} />
                {regenerating ? 'Regenerating…' : 'Regenerate'}
              </button>
            )}
          </div>
        </div>

        {loadingSummary ? (
          <div>
            {[0, 1, 2].map((i) => (
              <div key={i} style={{
                height: 12, borderRadius: 6, marginBottom: 10,
                background: 'rgba(255,255,255,0.06)', width: ['95%', '88%', '70%'][i],
              }} />
            ))}
          </div>
        ) : (
          <>
            <p style={{ color: C.text, fontSize: 15, lineHeight: 1.7, margin: 0, display: 'flex', gap: 8 }}>
              {(!summary || !summary.summary || /unavailable/i.test(summary.summary)) && (
                <AlertCircle size={18} color={C.amber2} style={{ flexShrink: 0, marginTop: 2 }} />
              )}
              <span>{summary?.summary || 'Summary unavailable — review the KPI cards below.'}</span>
            </p>
            {summary?.from_cache && summary?.age_hours != null && (
              <div style={{ color: C.muted, fontSize: 11.5, marginTop: 10 }}>
                Cached · {summary.age_hours < 1 ? 'under an hour' : `${Math.round(summary.age_hours)} hour${Math.round(summary.age_hours) === 1 ? '' : 's'}`} ago
              </div>
            )}
          </>
        )}
      </div>

      {error && (
        <div style={{ ...cardStyle, borderColor: C.red2, color: C.red2, marginBottom: 16 }}>{error}</div>
      )}

      {/* ── Section 3: KPI grid (2×4) ───────────────────────────────────── */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 14, marginBottom: 20 }}>
        {loadingKpis || !kpis
          ? Array.from({ length: 8 }).map((_, i) => (
              <div key={i} style={{ ...cardStyle, height: 96, opacity: 0.5 }} />
            ))
          : <KpiCards kpis={kpis} />}
      </div>

      {/* ── Section 4: Labor efficiency line chart (only with production) ── */}
      {kpis && kpis.units_produced > 0 && (
        <div style={{ ...cardStyle, marginBottom: 20 }}>
          <div style={{ fontWeight: 700, marginBottom: 12 }}>Labor Efficiency — Units per Person-Day</div>
          {trend.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={trend} margin={{ top: 6, right: 12, left: -10, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="date" stroke="#64748b" fontSize={12} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={12} tickLine={false} tickFormatter={(v) => `${v}`} unit=" u/p-d" width={70} />
                <Tooltip content={<ChartTip />} />
                <Line type="monotone" dataKey="efficiency" name="Efficiency" stroke={C.purple} strokeWidth={2} dot={{ fill: C.soft, r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p style={{ textAlign: 'center', padding: '2.5rem', color: C.muted }}>No daily production data for this period.</p>
          )}
        </div>
      )}

      {/* ── Section 5: COGS donut + PO fulfillment bar ──────────────────── */}
      {kpis && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 14 }}>
          <CogsDonut data={kpis.cogs_and_margin} />
          <PoFulfillment data={kpis.po_fulfillment} />
        </div>
      )}

      <style>{`@keyframes spin { to { transform: rotate(360deg); } } .spin { animation: spin 1s linear infinite; }`}</style>
    </div>
  );
}

// ─── KPI metric cards ────────────────────────────────────────────────────────
function MetricCard({ icon: Icon, iconColor, value, label, sub, unit, glow }) {
  return (
    <div style={{ ...cardStyle, ...(glow ? { boxShadow: '0 0 0 1px rgba(240,149,149,0.3)' } : {}) }}>
      <Icon size={20} color={iconColor} style={{ marginBottom: 10 }} />
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
        <span style={{ fontSize: 26, fontWeight: 700, color: C.text, lineHeight: 1.1, wordBreak: 'break-word' }}>{value}</span>
        {unit && <span style={{ fontSize: 12, color: C.muted }}>{unit}</span>}
      </div>
      <div style={{ fontSize: 12, color: C.muted, marginTop: 6 }}>{label}</div>
      {sub && <div style={{ fontSize: 12, color: C.soft, marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

function KpiCards({ kpis }) {
  const labor = kpis.labor_efficiency || {};
  const cm = kpis.cogs_and_margin || {};
  const top = kpis.top_revenue_sku || {};
  const po = kpis.po_fulfillment || {};
  const pr = kpis.payroll_ratio || {};
  const so = kpis.stockout_risk || {};

  const marginColor = cm.gross_margin_pct > 30 ? C.green2 : cm.gross_margin_pct > 0 ? C.amber2 : C.red2;
  const laborVal = (labor.units_per_person_day === 0 && (kpis.units_produced || 0) === 0)
    ? '—' : labor.units_per_person_day;

  return (
    <>
      <MetricCard icon={Package} iconColor={C.soft} value={kpis.units_produced ?? 0}
        label="Units produced this period" unit="units" />

      <MetricCard icon={Users} iconColor={C.green2} value={laborVal}
        label="Units per person-day" unit="u/p-d" />

      <MetricCard icon={ShoppingCart} iconColor={C.amber2} value={fmtRs(cm.cogs)}
        label="COGS this period" />

      <MetricCard icon={TrendingUp} iconColor={marginColor}
        value={cm.cogs > 0 || cm.revenue > 0 ? `${cm.gross_margin_pct ?? 0}%` : '—%'}
        label="Gross margin" />

      <MetricCard icon={Star} iconColor={C.amber2} value={top.item_name || '—'}
        label="Top selling product"
        sub={top.item_name ? fmtRs(top.total_revenue) : null} />

      <MetricCard icon={Truck} iconColor={C.green2}
        value={po.available ? `${po.fulfillment_rate_pct ?? '—'}%` : '—'}
        label="PO fulfillment rate"
        sub={po.available ? null : 'Enable Supply Chain module'} />

      <MetricCard icon={DollarSign} iconColor={(pr.ratio_pct ?? 0) > 40 ? C.amber2 : C.soft}
        value={pr.ratio_pct != null ? `${pr.ratio_pct}%` : '—'}
        label="Payroll as % of revenue"
        glow={(pr.ratio_pct ?? 0) > 50} />

      <MetricCard icon={AlertTriangle} iconColor={so.available && so.critical > 0 ? C.red2 : C.green2}
        value={so.available ? so.critical : '—'}
        label="Items at critical stockout risk"
        sub={so.available && so.warning > 0 ? `${so.warning} more at warning` : null} />
    </>
  );
}

// ─── COGS donut ──────────────────────────────────────────────────────────────
function CogsDonut({ data }) {
  const cogs = data?.cogs || 0;
  const profit = Math.max(0, (data?.revenue || 0) - cogs);
  if (!cogs || cogs <= 0) {
    return (
      <div style={{ ...cardStyle }}>
        <div style={{ fontWeight: 700, marginBottom: 12 }}>COGS Breakdown</div>
        <p style={{ color: C.muted, textAlign: 'center', padding: '2.5rem 0', fontSize: 13 }}>
          No production cost data for this period
        </p>
      </div>
    );
  }
  const pie = [
    { name: 'COGS', value: cogs, color: C.amber2 },
    { name: 'Gross Profit', value: profit, color: C.green },
  ];
  return (
    <div style={{ ...cardStyle }}>
      <div style={{ fontWeight: 700, marginBottom: 12 }}>COGS Breakdown</div>
      <div style={{ position: 'relative' }}>
        <ResponsiveContainer width="100%" height={220}>
          <PieChart>
            <Pie data={pie} cx="50%" cy="50%" innerRadius={55} outerRadius={80} paddingAngle={3} dataKey="value">
              {pie.map((e, i) => <Cell key={i} fill={e.color} />)}
            </Pie>
            <Tooltip
              formatter={(v) => fmtRs(v)}
              contentStyle={{ background: C.card, border: C.border, borderRadius: 8, color: C.text }}
            />
          </PieChart>
        </ResponsiveContainer>
        <div style={{
          position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%,-50%)',
          textAlign: 'center', pointerEvents: 'none',
        }}>
          <div style={{ fontSize: 20, fontWeight: 700, color: C.green2 }}>{data.gross_margin_pct}%</div>
          <div style={{ fontSize: 11, color: C.muted }}>margin</div>
        </div>
      </div>
      <div style={{ display: 'flex', justifyContent: 'center', gap: 18, marginTop: 8, fontSize: 12.5 }}>
        <span style={{ color: C.amber2 }}>● COGS: {fmtRs(cogs)}</span>
        <span style={{ color: C.green2 }}>● Gross Profit: {fmtRs(profit)}</span>
      </div>
    </div>
  );
}

// ─── PO fulfillment bar ──────────────────────────────────────────────────────
function PoFulfillment({ data }) {
  if (!data?.available) {
    return (
      <div style={{ ...cardStyle }}>
        <div style={{ fontWeight: 700, marginBottom: 12 }}>PO Fulfillment</div>
        <p style={{ color: C.muted, textAlign: 'center', padding: '2.5rem 0', fontSize: 13 }}>
          Enable Supply Chain module to track procurement performance
        </p>
      </div>
    );
  }
  const rate = data.fulfillment_rate_pct;
  return (
    <div style={{ ...cardStyle }}>
      <div style={{ fontWeight: 700, marginBottom: 16 }}>PO Fulfillment</div>
      <div style={{ fontSize: 30, fontWeight: 700, color: C.green2, marginBottom: 12 }}>
        {rate != null ? `${rate}%` : '—'}
      </div>
      <div style={{ background: C.inner, height: 12, borderRadius: 6, overflow: 'hidden' }}>
        <div style={{ width: `${rate || 0}%`, height: '100%', background: C.green, borderRadius: 6, transition: 'width 0.4s' }} />
      </div>
      <div style={{ color: C.muted, fontSize: 12.5, marginTop: 10 }}>
        {data.received_pos} of {data.total_pos} POs received this period
      </div>
    </div>
  );
}
