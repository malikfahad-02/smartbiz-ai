/**
 * SupplyChainPage.jsx
 * Supply Chain Management — vendors, purchase orders, an AI auto-reorder alert,
 * and a reorder forecast. Four tabs: Overview, Purchase Orders, Vendors, Forecast.
 *
 * Visible to every logged-in user. Admin-only actions (advancing PO status, which
 * on RECEIVED restocks inventory + books an expense; manual auto-reorder) are hidden
 * for non-admins — the backend enforces this regardless.
 */

import { useState, useEffect, useCallback, useMemo } from 'react';
import toast from 'react-hot-toast';
import {
  HiOutlineTruck,
  HiOutlineArrowPath,
  HiOutlinePlus,
  HiOutlineSparkles,
  HiOutlineMagnifyingGlass,
  HiOutlineCheckCircle,
  HiOutlinePaperAirplane,
  HiOutlineXMark,
  HiOutlineBuildingStorefront,
  HiOutlineClipboardDocumentList,
  HiOutlineChartBarSquare,
  HiOutlineBanknotes,
} from 'react-icons/hi2';
import {
  getScmKpis,
  getVendors,
  createVendor,
  getPurchaseOrders,
  createPurchaseOrder,
  updatePoStatus,
  getScmForecast,
  runAutoReorder,
} from '@/services/api';
import useAuthStore from '@/stores/authStore';
import Modal from '@/components/UI/Modal';
import Skeleton from '@/components/UI/Skeleton';
import './SupplyChainPage.css';

const TABS = [
  { key: 'overview', label: 'Overview', icon: HiOutlineChartBarSquare },
  { key: 'pos', label: 'Purchase Orders', icon: HiOutlineClipboardDocumentList },
  { key: 'vendors', label: 'Vendors', icon: HiOutlineBuildingStorefront },
  { key: 'forecast', label: 'Forecast', icon: HiOutlineSparkles },
];

const PO_STATUS_META = {
  DRAFT:     { color: '#94a3b8', bg: 'rgba(148,163,184,0.12)', border: 'rgba(148,163,184,0.35)' },
  SENT:      { color: '#60a5fa', bg: 'rgba(96,165,250,0.12)',  border: 'rgba(96,165,250,0.35)' },
  RECEIVED:  { color: '#34d399', bg: 'rgba(52,211,153,0.12)',  border: 'rgba(52,211,153,0.35)' },
  CANCELLED: { color: '#f87171', bg: 'rgba(248,113,113,0.12)', border: 'rgba(248,113,113,0.35)' },
};

const PO_STATUS_FILTERS = ['ALL', 'DRAFT', 'SENT', 'RECEIVED', 'CANCELLED'];

function money(v) {
  const n = Number(v || 0);
  return `PKR ${n.toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
}

export default function SupplyChainPage() {
  const user = useAuthStore((s) => s.user);
  const isAdmin = user?.role === 'Admin';

  const [activeTab, setActiveTab] = useState('overview');

  const [kpis, setKpis] = useState(null);
  const [loadingKpis, setLoadingKpis] = useState(true);

  const [pos, setPos] = useState([]);
  const [loadingPos, setLoadingPos] = useState(true);
  const [poFilter, setPoFilter] = useState('ALL');
  const [poSearch, setPoSearch] = useState('');
  const [busyPoId, setBusyPoId] = useState(null);

  const [vendors, setVendors] = useState([]);
  const [loadingVendors, setLoadingVendors] = useState(true);

  // Forecast is LAZY — only fetched when its tab is first activated.
  const [forecast, setForecast] = useState([]);
  const [loadingForecast, setLoadingForecast] = useState(false);
  const [forecastLoaded, setForecastLoaded] = useState(false);

  const [showNewPo, setShowNewPo] = useState(false);
  const [poPrefill, setPoPrefill] = useState(null);
  const [showNewVendor, setShowNewVendor] = useState(false);
  const [reordering, setReordering] = useState(false);

  // ── Loaders ────────────────────────────────────────────────────────────
  const loadKpis = useCallback(async () => {
    setLoadingKpis(true);
    const res = await getScmKpis();
    if (res.success) setKpis(res.data);
    setLoadingKpis(false);
  }, []);

  const loadPos = useCallback(async () => {
    setLoadingPos(true);
    const res = await getPurchaseOrders();
    if (res.success) setPos(Array.isArray(res.data) ? res.data : []);
    else toast.error(res.error || 'Failed to load purchase orders');
    setLoadingPos(false);
  }, []);

  const loadVendors = useCallback(async () => {
    setLoadingVendors(true);
    const res = await getVendors();
    if (res.success) setVendors(Array.isArray(res.data) ? res.data : []);
    else toast.error(res.error || 'Failed to load vendors');
    setLoadingVendors(false);
  }, []);

  const loadForecast = useCallback(async () => {
    setLoadingForecast(true);
    const res = await getScmForecast();
    if (res.success) setForecast(Array.isArray(res.data) ? res.data : []);
    else toast.error(res.error || 'Failed to load forecast');
    setLoadingForecast(false);
    setForecastLoaded(true);
  }, []);

  useEffect(() => {
    loadKpis();
    loadPos();
    loadVendors();
  }, [loadKpis, loadPos, loadVendors]);

  // Lazy-load the forecast the first time its tab is opened.
  useEffect(() => {
    if (activeTab === 'forecast' && !forecastLoaded) loadForecast();
  }, [activeTab, forecastLoaded, loadForecast]);

  useEffect(() => {
    const handler = () => { loadKpis(); loadPos(); };
    window.addEventListener('databaseUpdated', handler);
    return () => window.removeEventListener('databaseUpdated', handler);
  }, [loadKpis, loadPos]);

  // ── PO status actions ─────────────────────────────────────────────────
  const advance = async (po, status) => {
    if (status === 'RECEIVED') {
      const ok = window.confirm(
        `Mark PO #${po.po_id} (${po.quantity}x ${po.item_name}) as RECEIVED?\n\n` +
        'This restocks the target inventory and books a Procurement expense. This cannot be undone.'
      );
      if (!ok) return;
    }
    setBusyPoId(po.po_id);
    try {
      const res = await updatePoStatus(po.po_id, status);
      if (res.success) {
        if (status === 'RECEIVED') {
          const r = res.data?.restocked;
          toast.success(`Received ${r?.quantity ?? po.quantity}x ${r?.item_name ?? po.item_name} — stock & finance updated`);
        } else {
          toast.success(`PO #${po.po_id} → ${status}`);
        }
        loadPos();
        loadKpis();
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
      } else {
        toast.error(res.error || 'Status update failed');
      }
    } finally {
      setBusyPoId(null);
    }
  };

  const triggerReorder = async () => {
    setReordering(true);
    try {
      const res = await runAutoReorder();
      if (res.success) {
        const d = res.data || {};
        toast.success(`Auto-reorder: ${d.created ?? 0} draft PO(s) created, ${d.skipped ?? 0} skipped`);
        loadPos();
        loadKpis();
      } else {
        toast.error(res.error || 'Auto-reorder failed');
      }
    } finally {
      setReordering(false);
    }
  };

  const openNewPo = (prefill = null) => { setPoPrefill(prefill); setShowNewPo(true); };

  const quickOrder = (row) => openNewPo({
    item_name: row.item_name,
    sku: row.sku || '',
    unit_cost: row.unit_cost || 0,
    target_table: row.target_table || 'inventory_items',
    quantity: row.suggested_order_qty || 1,
  });

  const filteredPos = useMemo(() => {
    let rows = pos;
    if (poFilter !== 'ALL') rows = rows.filter((p) => p.status === poFilter);
    const q = poSearch.trim().toLowerCase();
    if (q) {
      rows = rows.filter((p) =>
        (p.item_name || '').toLowerCase().includes(q) ||
        (p.vendor_name || '').toLowerCase().includes(q) ||
        String(p.po_id).includes(q)
      );
    }
    return rows;
  }, [pos, poFilter, poSearch]);

  const kpiCards = [
    { label: 'Active Vendors', value: kpis?.active_vendors, icon: HiOutlineBuildingStorefront, color: '#60a5fa' },
    { label: 'Open POs', value: kpis?.open_pos, icon: HiOutlineClipboardDocumentList, color: '#a78bfa' },
    { label: 'Pending Value', value: money(kpis?.pending_value), icon: HiOutlineBanknotes, color: '#fbbf24', wide: true },
    { label: 'Received (mo)', value: kpis?.received_this_month, icon: HiOutlineCheckCircle, color: '#34d399' },
    { label: 'Spend (mo)', value: money(kpis?.spend_this_month), icon: HiOutlineBanknotes, color: '#f472b6', wide: true },
  ];

  const showAiAlert = !!(kpis && kpis.auto_draft_pos > 0);

  return (
    <div className="scm-page fade-in">
      {/* Header */}
      <div className="scm-header">
        <div>
          <h1 className="scm-title">
            <HiOutlineTruck className="scm-title-icon" />
            Supply Chain
          </h1>
          <p className="scm-subtitle">Vendors, purchase orders, and AI-driven auto-reordering</p>
        </div>
        <div className="scm-header-actions">
          <button className="scm-btn scm-btn-ghost" onClick={() => { loadKpis(); loadPos(); loadVendors(); }}>
            <HiOutlineArrowPath /> Refresh
          </button>
          {isAdmin && (
            <button className="scm-btn scm-btn-ghost" onClick={triggerReorder} disabled={reordering}>
              {reordering ? <HiOutlineArrowPath className="spin" /> : <HiOutlineSparkles />} Run Auto-Reorder
            </button>
          )}
          <button className="scm-btn scm-btn-primary" onClick={() => openNewPo()}>
            <HiOutlinePlus /> New PO
          </button>
        </div>
      </div>

      {/* KPI strip */}
      <div className="scm-kpis">
        {loadingKpis
          ? Array.from({ length: 5 }).map((_, i) => (
              <div className="scm-kpi-card card-static" key={i}>
                <Skeleton variant="text" count={2} />
              </div>
            ))
          : kpiCards.map((k) => {
              const Icon = k.icon;
              return (
                <div className={`scm-kpi-card card-static ${k.wide ? 'scm-kpi-wide' : ''}`} key={k.label}>
                  <div className="scm-kpi-icon" style={{ background: `${k.color}1f`, color: k.color }}>
                    <Icon />
                  </div>
                  <div className="scm-kpi-meta">
                    <span className="scm-kpi-value">{k.value ?? 0}</span>
                    <span className="scm-kpi-label">{k.label}</span>
                  </div>
                </div>
              );
            })}
      </div>

      {/* AI auto-reorder alert — only when auto-generated DRAFT POs exist */}
      {showAiAlert && (
        <div className="scm-ai-alert">
          <HiOutlineSparkles className="scm-ai-icon" />
          <div className="scm-ai-text">
            <strong>{kpis.auto_draft_pos} auto-generated draft purchase order{kpis.auto_draft_pos !== 1 ? 's' : ''}</strong>{' '}
            from the low-stock scan {kpis.auto_draft_pos !== 1 ? 'are' : 'is'} awaiting review.
          </div>
          <button className="scm-btn scm-btn-primary scm-btn-sm" onClick={() => { setActiveTab('pos'); setPoFilter('DRAFT'); }}>
            Review drafts
          </button>
        </div>
      )}

      {/* Tabs */}
      <div className="scm-tabs">
        {TABS.map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.key}
              className={`scm-tab ${activeTab === t.key ? 'active' : ''}`}
              onClick={() => setActiveTab(t.key)}
            >
              <Icon /> {t.label}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      {activeTab === 'overview' && (
        <OverviewTab kpis={kpis} loading={loadingKpis} pos={pos} onGoto={setActiveTab} />
      )}

      {activeTab === 'pos' && (
        <PurchaseOrdersTab
          pos={filteredPos}
          loading={loadingPos}
          isAdmin={isAdmin}
          filter={poFilter}
          setFilter={setPoFilter}
          search={poSearch}
          setSearch={setPoSearch}
          busyPoId={busyPoId}
          onAdvance={advance}
          onNew={() => openNewPo()}
        />
      )}

      {activeTab === 'vendors' && (
        <VendorsTab
          vendors={vendors}
          loading={loadingVendors}
          onAdd={() => setShowNewVendor(true)}
        />
      )}

      {activeTab === 'forecast' && (
        <ForecastTab
          forecast={forecast}
          loading={loadingForecast}
          onQuickOrder={quickOrder}
        />
      )}

      {showNewPo && (
        <NewPoModal
          vendors={vendors}
          prefill={poPrefill}
          onClose={() => { setShowNewPo(false); setPoPrefill(null); }}
          onCreated={() => { setShowNewPo(false); setPoPrefill(null); loadPos(); loadKpis(); }}
        />
      )}

      {showNewVendor && (
        <NewVendorModal
          onClose={() => setShowNewVendor(false)}
          onCreated={() => { setShowNewVendor(false); loadVendors(); loadKpis(); }}
        />
      )}
    </div>
  );
}

// ===========================================================================
// Overview tab
// ===========================================================================
function OverviewTab({ kpis, loading, pos, onGoto }) {
  const recentReceived = useMemo(
    () => pos.filter((p) => p.status === 'RECEIVED').slice(0, 5),
    [pos]
  );
  if (loading) {
    return <div className="scm-card card-static"><Skeleton variant="text" count={4} /></div>;
  }
  return (
    <div className="scm-overview">
      <div className="scm-card card-static">
        <h3 className="scm-card-title">Procurement summary</h3>
        <div className="scm-summary-grid">
          <div><span className="scm-sum-label">Active vendors</span><span className="scm-sum-val">{kpis?.active_vendors ?? 0}</span></div>
          <div><span className="scm-sum-label">Open POs</span><span className="scm-sum-val">{kpis?.open_pos ?? 0}</span></div>
          <div><span className="scm-sum-label">Auto drafts</span><span className="scm-sum-val">{kpis?.auto_draft_pos ?? 0}</span></div>
          <div><span className="scm-sum-label">Pending value</span><span className="scm-sum-val">{money(kpis?.pending_value)}</span></div>
          <div><span className="scm-sum-label">Received this month</span><span className="scm-sum-val">{kpis?.received_this_month ?? 0}</span></div>
          <div><span className="scm-sum-label">Spend this month</span><span className="scm-sum-val">{money(kpis?.spend_this_month)}</span></div>
        </div>
        <button className="scm-btn scm-btn-ghost" onClick={() => onGoto('forecast')} style={{ marginTop: 14 }}>
          <HiOutlineSparkles /> View reorder forecast
        </button>
      </div>

      <div className="scm-card card-static">
        <h3 className="scm-card-title">Recently received</h3>
        {recentReceived.length === 0 ? (
          <p className="scm-muted">No received purchase orders yet.</p>
        ) : (
          <ul className="scm-recent-list">
            {recentReceived.map((p) => (
              <li key={p.po_id}>
                <span className="scm-recent-name">{p.quantity}× {p.item_name}</span>
                <span className="scm-recent-meta">{money(p.total_cost)}{p.vendor_name ? ` · ${p.vendor_name}` : ''}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

// ===========================================================================
// Purchase Orders tab
// ===========================================================================
function PoStatusPill({ status }) {
  const m = PO_STATUS_META[status] || PO_STATUS_META.DRAFT;
  return (
    <span className="scm-status-pill" style={{ background: m.bg, border: `1px solid ${m.border}`, color: m.color }}>
      <span className="scm-status-dot" style={{ background: m.color }} />
      {status}
    </span>
  );
}

function PurchaseOrdersTab({ pos, loading, isAdmin, filter, setFilter, search, setSearch, busyPoId, onAdvance, onNew }) {
  return (
    <>
      <div className="scm-controls">
        <div className="scm-filter-pills">
          {PO_STATUS_FILTERS.map((s) => (
            <button key={s} className={`scm-pill ${filter === s ? 'active' : ''}`} onClick={() => setFilter(s)}>
              {s === 'ALL' ? 'All' : s.charAt(0) + s.slice(1).toLowerCase()}
            </button>
          ))}
        </div>
        <div className="scm-controls-right">
          <div className="scm-search">
            <HiOutlineMagnifyingGlass className="scm-search-icon" />
            <input placeholder="Search item, vendor, PO #…" value={search} onChange={(e) => setSearch(e.target.value)} />
          </div>
          <button className="scm-btn scm-btn-primary" onClick={onNew}><HiOutlinePlus /> New PO</button>
        </div>
      </div>

      <div className="scm-table-card card-static">
        {loading ? (
          <div className="scm-state"><HiOutlineArrowPath className="spin" /> <span>Loading purchase orders…</span></div>
        ) : pos.length === 0 ? (
          <div className="scm-state"><span className="scm-empty-icon">📦</span><p>No purchase orders.</p></div>
        ) : (
          <div className="scm-table-wrap">
            <table className="scm-table">
              <thead>
                <tr>
                  <th style={{ width: 56 }}>#</th>
                  <th>Item</th>
                  <th>Vendor</th>
                  <th style={{ textAlign: 'right' }}>Qty</th>
                  <th style={{ textAlign: 'right' }}>Total</th>
                  <th>Target</th>
                  <th style={{ textAlign: 'center' }}>Status</th>
                  {isAdmin && <th style={{ textAlign: 'center' }}>Actions</th>}
                </tr>
              </thead>
              <tbody>
                {pos.map((p) => {
                  const busy = busyPoId === p.po_id;
                  return (
                    <tr key={p.po_id}>
                      <td className="scm-cell-id">{p.po_id}</td>
                      <td>
                        <div className="scm-item">
                          <span className="scm-item-name">{p.item_name}</span>
                          {p.is_auto_generated && <span className="scm-auto-badge">AI auto</span>}
                        </div>
                      </td>
                      <td>{p.vendor_name || <span className="scm-muted">—</span>}</td>
                      <td style={{ textAlign: 'right', fontWeight: 600 }}>{p.quantity}</td>
                      <td style={{ textAlign: 'right' }}>{money(p.total_cost)}</td>
                      <td><span className="scm-target">{p.target_table === 'raw_materials' ? 'Raw Material' : 'Inventory'}</span></td>
                      <td style={{ textAlign: 'center' }}><PoStatusPill status={p.status} /></td>
                      {isAdmin && (
                        <td style={{ textAlign: 'center' }}>
                          <div className="scm-actions">
                            {p.status === 'DRAFT' && (
                              <button className="scm-mini scm-mini-blue" disabled={busy} onClick={() => onAdvance(p, 'SENT')}>
                                <HiOutlinePaperAirplane /> Send
                              </button>
                            )}
                            {(p.status === 'DRAFT' || p.status === 'SENT') && (
                              <>
                                <button className="scm-mini scm-mini-green" disabled={busy} onClick={() => onAdvance(p, 'RECEIVED')}>
                                  <HiOutlineCheckCircle /> Receive
                                </button>
                                <button className="scm-mini scm-mini-red" disabled={busy} onClick={() => onAdvance(p, 'CANCELLED')}>
                                  <HiOutlineXMark />
                                </button>
                              </>
                            )}
                            {(p.status === 'RECEIVED' || p.status === 'CANCELLED') && <span className="scm-muted">—</span>}
                          </div>
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}

// ===========================================================================
// Vendors tab
// ===========================================================================
function VendorsTab({ vendors, loading, onAdd }) {
  return (
    <>
      <div className="scm-controls">
        <span className="scm-count">{vendors.length} vendor{vendors.length !== 1 ? 's' : ''}</span>
        <button className="scm-btn scm-btn-primary" onClick={onAdd}><HiOutlinePlus /> Add Vendor</button>
      </div>
      <div className="scm-table-card card-static">
        {loading ? (
          <div className="scm-state"><HiOutlineArrowPath className="spin" /> <span>Loading vendors…</span></div>
        ) : vendors.length === 0 ? (
          <div className="scm-state"><span className="scm-empty-icon">🏪</span><p>No vendors yet.</p></div>
        ) : (
          <div className="scm-table-wrap">
            <table className="scm-table">
              <thead>
                <tr>
                  <th style={{ width: 56 }}>#</th>
                  <th>Name</th>
                  <th>Contact</th>
                  <th style={{ textAlign: 'right' }}>Lead time</th>
                  <th style={{ textAlign: 'center' }}>Active</th>
                </tr>
              </thead>
              <tbody>
                {vendors.map((v) => (
                  <tr key={v.vendor_id}>
                    <td className="scm-cell-id">{v.vendor_id}</td>
                    <td className="scm-item-name">{v.name}</td>
                    <td>
                      <div className="scm-contact">
                        {v.contact_email && <span>{v.contact_email}</span>}
                        {v.contact_phone && <span className="scm-muted">{v.contact_phone}</span>}
                        {!v.contact_email && !v.contact_phone && <span className="scm-muted">—</span>}
                      </div>
                    </td>
                    <td style={{ textAlign: 'right' }}>{v.lead_time_days}d</td>
                    <td style={{ textAlign: 'center' }}>
                      {v.is_active
                        ? <span className="scm-status-pill" style={{ background: PO_STATUS_META.RECEIVED.bg, border: `1px solid ${PO_STATUS_META.RECEIVED.border}`, color: PO_STATUS_META.RECEIVED.color }}>Active</span>
                        : <span className="scm-muted">Inactive</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}

// ===========================================================================
// Forecast tab (lazy loaded by the parent)
// ===========================================================================
function ForecastTab({ forecast, loading, onQuickOrder }) {
  if (loading) {
    return <div className="scm-table-card card-static"><div className="scm-state"><HiOutlineArrowPath className="spin" /> <span>Computing forecast…</span></div></div>;
  }
  return (
    <div className="scm-table-card card-static">
      {forecast.length === 0 ? (
        <div className="scm-state"><span className="scm-empty-icon">✅</span><p>Nothing needs reordering — all stock is above its reorder level.</p></div>
      ) : (
        <div className="scm-table-wrap">
          <table className="scm-table">
            <thead>
              <tr>
                <th>Item</th>
                <th>Source</th>
                <th style={{ textAlign: 'right' }}>In stock</th>
                <th style={{ textAlign: 'right' }}>Reorder at</th>
                <th style={{ textAlign: 'right' }}>Suggested</th>
                <th style={{ textAlign: 'center' }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {forecast.map((r, i) => (
                <tr key={`${r.target_table}-${r.item_name}-${i}`}>
                  <td className="scm-item-name">{r.item_name}</td>
                  <td><span className="scm-target">{r.target_table === 'raw_materials' ? 'Raw Material' : 'Inventory'}</span></td>
                  <td style={{ textAlign: 'right', color: r.current_qty === 0 ? '#f87171' : undefined, fontWeight: 600 }}>{r.current_qty}</td>
                  <td style={{ textAlign: 'right' }}>{r.reorder_level}</td>
                  <td style={{ textAlign: 'right', fontWeight: 700, color: '#60a5fa' }}>{r.suggested_order_qty}</td>
                  <td style={{ textAlign: 'center' }}>
                    {r.has_open_po ? (
                      <span className="scm-muted">PO open</span>
                    ) : (
                      <button className="scm-mini scm-mini-blue" onClick={() => onQuickOrder(r)}>
                        <HiOutlinePlus /> Quick Order
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

// ===========================================================================
// New Purchase Order modal
// ===========================================================================
function NewPoModal({ vendors, prefill, onClose, onCreated }) {
  const [itemName, setItemName] = useState(prefill?.item_name || '');
  const [sku, setSku] = useState(prefill?.sku || '');
  const [quantity, setQuantity] = useState(prefill?.quantity ?? '');
  const [unitCost, setUnitCost] = useState(prefill?.unit_cost ?? '');
  const [vendorId, setVendorId] = useState('');
  const [targetTable, setTargetTable] = useState(prefill?.target_table || 'inventory_items');
  const [expectedDate, setExpectedDate] = useState('');
  const [notes, setNotes] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    if (!itemName.trim()) { toast.error('Item name is required'); return; }
    const q = parseInt(quantity, 10);
    if (!q || q <= 0) { toast.error('Quantity must be greater than 0'); return; }
    setBusy(true);
    try {
      const res = await createPurchaseOrder({
        item_name: itemName.trim(),
        quantity: q,
        unit_cost: parseFloat(unitCost) || 0,
        vendor_id: vendorId ? parseInt(vendorId, 10) : null,
        sku: sku.trim() || null,
        target_table: targetTable,
        expected_date: expectedDate || null,
        notes: notes.trim() || null,
      });
      if (res.success) { toast.success('Purchase order created'); onCreated(); }
      else toast.error(res.error || 'Failed to create PO');
    } finally {
      setBusy(false);
    }
  };

  const lineTotal = (parseFloat(quantity) || 0) * (parseFloat(unitCost) || 0);

  const footer = (
    <>
      <button className="scm-btn scm-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="scm-btn scm-btn-primary" onClick={submit} disabled={busy} form="new-po-form">
        {busy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePlus />} Create PO
      </button>
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title="New Purchase Order" footer={footer} size="md">
      <form id="new-po-form" className="scm-form" onSubmit={submit}>
        <label className="scm-field">
          <span>Item *</span>
          <input value={itemName} onChange={(e) => setItemName(e.target.value)} placeholder="e.g. Steel Sheet" required />
        </label>
        <div className="scm-field-row">
          <label className="scm-field">
            <span>Quantity *</span>
            <input type="number" min="1" value={quantity} onChange={(e) => setQuantity(e.target.value)} placeholder="e.g. 100" required />
          </label>
          <label className="scm-field">
            <span>Unit Cost</span>
            <input type="number" min="0" step="0.01" value={unitCost} onChange={(e) => setUnitCost(e.target.value)} placeholder="0.00" />
          </label>
        </div>
        <div className="scm-field-row">
          <label className="scm-field">
            <span>Vendor</span>
            <select value={vendorId} onChange={(e) => setVendorId(e.target.value)}>
              <option value="">— None —</option>
              {vendors.map((v) => <option key={v.vendor_id} value={v.vendor_id}>{v.name}</option>)}
            </select>
          </label>
          <label className="scm-field">
            <span>Restock into</span>
            <select value={targetTable} onChange={(e) => setTargetTable(e.target.value)}>
              <option value="inventory_items">Inventory (finished goods)</option>
              <option value="raw_materials">Raw Materials</option>
            </select>
          </label>
        </div>
        <div className="scm-field-row">
          <label className="scm-field">
            <span>SKU</span>
            <input value={sku} onChange={(e) => setSku(e.target.value)} placeholder="optional" />
          </label>
          <label className="scm-field">
            <span>Expected Date</span>
            <input type="date" value={expectedDate} onChange={(e) => setExpectedDate(e.target.value)} />
          </label>
        </div>
        <label className="scm-field">
          <span>Notes</span>
          <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="optional" />
        </label>
        <div className="scm-line-total">
          <span>Line total</span>
          <strong>{money(lineTotal)}</strong>
        </div>
      </form>
    </Modal>
  );
}

// ===========================================================================
// New Vendor modal
// ===========================================================================
function NewVendorModal({ onClose, onCreated }) {
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [phone, setPhone] = useState('');
  const [leadTime, setLeadTime] = useState(7);
  const [address, setAddress] = useState('');
  const [notes, setNotes] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    if (!name.trim()) { toast.error('Vendor name is required'); return; }
    const lt = parseInt(leadTime, 10);
    if (!lt || lt < 1) { toast.error('Lead time must be at least 1 day'); return; }
    setBusy(true);
    try {
      const res = await createVendor({
        name: name.trim(),
        contact_email: email.trim() || null,
        contact_phone: phone.trim() || null,
        lead_time_days: lt,
        address: address.trim() || null,
        notes: notes.trim() || null,
      });
      if (res.success) { toast.success('Vendor added'); onCreated(); }
      else toast.error(res.error || 'Failed to add vendor');
    } finally {
      setBusy(false);
    }
  };

  const footer = (
    <>
      <button className="scm-btn scm-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="scm-btn scm-btn-primary" onClick={submit} disabled={busy} form="new-vendor-form">
        {busy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePlus />} Add Vendor
      </button>
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title="Add Vendor" footer={footer} size="md">
      <form id="new-vendor-form" className="scm-form" onSubmit={submit}>
        <label className="scm-field">
          <span>Name *</span>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Acme Supplies" required />
        </label>
        <div className="scm-field-row">
          <label className="scm-field">
            <span>Email</span>
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="optional" />
          </label>
          <label className="scm-field">
            <span>Phone</span>
            <input value={phone} onChange={(e) => setPhone(e.target.value)} placeholder="optional" />
          </label>
        </div>
        <label className="scm-field" style={{ maxWidth: 200 }}>
          <span>Lead Time (days) *</span>
          <input type="number" min="1" value={leadTime} onChange={(e) => setLeadTime(e.target.value)} required />
        </label>
        <label className="scm-field">
          <span>Address</span>
          <input value={address} onChange={(e) => setAddress(e.target.value)} placeholder="optional" />
        </label>
        <label className="scm-field">
          <span>Notes</span>
          <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="optional" />
        </label>
      </form>
    </Modal>
  );
}
