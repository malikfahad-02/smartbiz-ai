/**
 * AIFeedbackPage.jsx
 * Admin-only dashboard of thumbs-down feedback on AI responses — the query
 * patterns that need improvement. Route: /admin/ai-feedback.
 */

import { useState, useEffect, useCallback, Fragment } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { ThumbsDown, RefreshCw, ChevronDown, ChevronRight } from 'lucide-react';
import { getFeedbackStats } from '@/services/api';
import { useIsAdmin } from '@/stores/authStore';

const PURPLE = '#534AB7';
const CARD_BG = '#22223a';
const INNER_BG = '#16162a';
const TEXT = '#e0dff5';
const MUTED = '#888780';
const BORDER = '0.5px solid rgba(255,255,255,0.07)';

const RANGES = [
  { value: 7, label: 'Last 7 days' },
  { value: 30, label: 'Last 30 days' },
  { value: 90, label: 'Last 90 days' },
];

const FEEDBACK_LABELS = {
  wrong_answer: 'Wrong Answer',
  wrong_table: 'Wrong Table',
  not_understood: "Didn't Understand",
  hallucinated: 'Made Up Data',
  other: 'Other',
};

function prettyLabel(v) {
  if (v === null || v === undefined || v === '') return 'Unknown';
  return FEEDBACK_LABELS[v] || v;
}

function fmtTime(iso) {
  if (!iso) return '—';
  try { return new Date(iso).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }); }
  catch { return iso; }
}

const card = {
  background: CARD_BG,
  border: BORDER,
  borderRadius: 12,
  padding: 18,
};

export default function AIFeedbackPage() {
  const isAdmin = useIsAdmin();
  const [days, setDays] = useState(30);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [expanded, setExpanded] = useState(null); // expanded "most flagged" query

  const load = useCallback(async () => {
    setLoading(true);
    setError('');
    const res = await getFeedbackStats(days);
    if (res && res.success) {
      setStats(res.data);
    } else {
      setError((res && res.error) || 'Failed to load feedback stats.');
    }
    setLoading(false);
  }, [days]);

  useEffect(() => { load(); }, [load]);

  if (!isAdmin) {
    return (
      <div style={{ padding: 32, color: TEXT }}>
        <h2 style={{ margin: 0 }}>AI Feedback</h2>
        <p style={{ color: MUTED }}>Access denied. Contact your Admin if you need access to this resource.</p>
      </div>
    );
  }

  const byType = (stats?.by_feedback_type || []).map((r) => ({ name: prettyLabel(r.label), count: r.count }));
  const byTable = (stats?.by_target_table || []).map((r) => ({ name: prettyLabel(r.label), count: r.count }));

  const mostCommonIssue = byType.length ? byType[0].name : '—';
  const mostFlaggedTable = byTable.length ? byTable[0].name : '—';
  const mostFlaggedIntent = (stats?.by_intent || []).length ? prettyLabel(stats.by_intent[0].label) : '—';

  const kpis = [
    { label: `Total flags (last ${days}d)`, value: stats?.total_flags ?? 0 },
    { label: 'Most common issue', value: mostCommonIssue },
    { label: 'Most flagged table', value: mostFlaggedTable },
    { label: 'Most flagged intent', value: mostFlaggedIntent },
  ];

  return (
    <div style={{ padding: 28, color: TEXT }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 20 }}>
        <div>
          <h2 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
            <ThumbsDown size={22} /> AI Feedback
          </h2>
          <p style={{ margin: '4px 0 0', color: MUTED, fontSize: 14 }}>Query patterns that need improvement</p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ display: 'flex', background: INNER_BG, borderRadius: 8, padding: 3 }}>
            {RANGES.map((r) => (
              <button
                key={r.value}
                onClick={() => setDays(r.value)}
                style={{
                  padding: '6px 12px', border: 'none', borderRadius: 6, cursor: 'pointer',
                  fontSize: 13, fontWeight: 600,
                  background: days === r.value ? PURPLE : 'transparent',
                  color: days === r.value ? '#fff' : MUTED,
                }}
              >
                {r.label}
              </button>
            ))}
          </div>
          <button
            onClick={load}
            title="Refresh"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, padding: '7px 12px', border: BORDER, borderRadius: 8, background: INNER_BG, color: TEXT, cursor: 'pointer', fontSize: 13 }}
          >
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {error && (
        <div style={{ ...card, borderColor: '#F09595', color: '#f3c4c4', marginBottom: 16 }}>{error}</div>
      )}
      {loading ? (
        <div style={{ ...card, textAlign: 'center', color: MUTED }}>Loading feedback…</div>
      ) : (
        <>
          {/* Row 1 — KPI cards */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 14, marginBottom: 18 }}>
            {kpis.map((k) => (
              <div key={k.label} style={card}>
                <div style={{ color: MUTED, fontSize: 12.5, marginBottom: 8 }}>{k.label}</div>
                <div style={{ fontSize: 24, fontWeight: 700 }}>{k.value}</div>
              </div>
            ))}
          </div>

          {/* Row 2 — charts */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 14, marginBottom: 18 }}>
            <div style={card}>
              <div style={{ fontWeight: 700, marginBottom: 12 }}>Flags by issue type</div>
              <FlagBarChart data={byType} />
            </div>
            <div style={card}>
              <div style={{ fontWeight: 700, marginBottom: 12 }}>Flags by table</div>
              <FlagBarChart data={byTable} />
            </div>
          </div>

          {/* Row 3 — most flagged queries */}
          <div style={{ ...card, marginBottom: 18 }}>
            <div style={{ fontWeight: 700, marginBottom: 12 }}>Most flagged queries</div>
            <FlagTable
              head={['Query', 'Times flagged', 'Last seen', '']}
              empty="No flagged queries in this period."
              rows={(stats?.most_flagged_queries || []).map((q, i) => ({
                key: i,
                expandable: true,
                expanded: expanded === i,
                onToggle: () => setExpanded(expanded === i ? null : i),
                query: q.user_query,
                cells: [
                  <span style={{ color: TEXT }}>{q.user_query}</span>,
                  <span>{q.times_flagged}</span>,
                  <span style={{ color: MUTED }}>{fmtTime(q.last_flagged)}</span>,
                ],
              }))}
              recentFlags={stats?.recent_flags || []}
              expandedIdx={expanded}
              expandedQuery={(stats?.most_flagged_queries || [])[expanded]?.user_query}
            />
          </div>

          {/* Row 4 — recent flags */}
          <div style={card}>
            <div style={{ fontWeight: 700, marginBottom: 12 }}>Recent flags</div>
            <SimpleTable
              head={['Time', 'User', 'Query', 'Issue', 'Table', 'Comment']}
              empty="No flags yet."
              rows={(stats?.recent_flags || []).map((f) => [
                fmtTime(f.created_at),
                f.user_name || `#${f.user_id ?? '—'}`,
                f.user_query,
                prettyLabel(f.feedback_type),
                f.target_table || '—',
                f.user_comment || '—',
              ])}
            />
          </div>
        </>
      )}
    </div>
  );
}

function FlagBarChart({ data }) {
  if (!data.length) {
    return <div style={{ color: MUTED, fontSize: 13, padding: '24px 0', textAlign: 'center' }}>No data for this period.</div>;
  }
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 4, right: 8, left: -16, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
        <XAxis dataKey="name" tick={{ fill: MUTED, fontSize: 11 }} interval={0} angle={-15} textAnchor="end" height={50} />
        <YAxis allowDecimals={false} tick={{ fill: MUTED, fontSize: 11 }} />
        <Tooltip
          cursor={{ fill: 'rgba(83,74,183,0.12)' }}
          contentStyle={{ background: INNER_BG, border: BORDER, borderRadius: 8, color: TEXT }}
        />
        <Bar dataKey="count" radius={[6, 6, 0, 0]}>
          {data.map((_, i) => <Cell key={i} fill={PURPLE} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function FlagTable({ head, rows, empty, recentFlags, expandedIdx, expandedQuery }) {
  if (!rows.length) {
    return <div style={{ color: MUTED, fontSize: 13, padding: '12px 0' }}>{empty}</div>;
  }
  const examples = (recentFlags || []).filter((f) => f.user_query === expandedQuery).slice(0, 5);
  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} style={{ textAlign: 'left', padding: '8px 10px', color: MUTED, fontWeight: 600, borderBottom: BORDER, whiteSpace: 'nowrap' }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <Fragment key={r.key}>
              <tr style={{ cursor: r.expandable ? 'pointer' : 'default' }} onClick={r.onToggle}>
                {r.cells.map((c, ci) => (
                  <td key={ci} style={{ padding: '9px 10px', borderBottom: BORDER, verticalAlign: 'top' }}>{c}</td>
                ))}
                <td style={{ padding: '9px 10px', borderBottom: BORDER }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: PURPLE, fontSize: 12.5 }}>
                    {r.expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />} View examples
                  </span>
                </td>
              </tr>
              {r.expanded && (
                <tr>
                  <td colSpan={4} style={{ padding: '10px 14px', background: INNER_BG, borderBottom: BORDER }}>
                    {examples.length ? examples.map((ex) => (
                      <div key={ex.id} style={{ marginBottom: 8, fontSize: 12.5 }}>
                        <span style={{ color: MUTED }}>{fmtTime(ex.created_at)} · {ex.user_name || '—'} · {prettyLabel(ex.feedback_type)}</span>
                        {ex.user_comment && <div style={{ color: TEXT, marginTop: 2 }}>“{ex.user_comment}”</div>}
                      </div>
                    )) : <span style={{ color: MUTED, fontSize: 12.5 }}>No detailed examples in the recent-flags window.</span>}
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SimpleTable({ head, rows, empty }) {
  if (!rows.length) {
    return <div style={{ color: MUTED, fontSize: 13, padding: '12px 0' }}>{empty}</div>;
  }
  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} style={{ textAlign: 'left', padding: '8px 10px', color: MUTED, fontWeight: 600, borderBottom: BORDER, whiteSpace: 'nowrap' }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, ri) => (
            <tr key={ri}>
              {row.map((cell, ci) => (
                <td key={ci} style={{ padding: '9px 10px', borderBottom: BORDER, verticalAlign: 'top', color: ci === 0 ? MUTED : TEXT }}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
