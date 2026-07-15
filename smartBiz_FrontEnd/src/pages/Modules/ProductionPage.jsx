/**
 * ProductionPage.jsx
 * Production & Manufacturing module — view production batches, advance them through
 * their lifecycle (PENDING → ASSEMBLING → QC → FINISHED), create batches via a form
 * or natural language, and manage Bill-of-Materials (BOM) rules.
 *
 * Visible to every logged-in user. Admin-only actions (status advance, create batch,
 * BOM management) are hidden for non-admins — the backend also enforces this, so this
 * is purely a UX nicety.
 */

import { useState, useEffect, useCallback, useMemo } from 'react';
import toast from 'react-hot-toast';
import {
  HiOutlineWrenchScrewdriver,
  HiOutlineArrowPath,
  HiOutlinePlus,
  HiOutlineSparkles,
  HiOutlineMagnifyingGlass,
  HiOutlineCheckCircle,
  HiOutlineClipboardDocumentList,
  HiOutlineExclamationTriangle,
  HiOutlineTrash,
  HiOutlineCog6Tooth,
} from 'react-icons/hi2';
import {
  getProductionKpis,
  getProductionBatches,
  createProductionBatch,
  updateBatchStatus,
  getBomItems,
  createBomItem,
  deleteBomItem,
  getData,
  fetchRawMaterials,
  createInventoryProduct,
  createRawMaterial,
  getVendors,
  createVendorFull,
  getCostConfig,
  getBatchCost,
  getUniversalCostConfig,
  updateUniversalCostConfig,
} from '@/services/api';
import useAuthStore from '@/stores/authStore';
import Modal from '@/components/UI/Modal';
import UnitSelect from '@/components/UnitSelect';
import ProductCostConfigModal from '@/components/ProductCostConfigModal';
import BatchCostBreakdownCard from '@/components/BatchCostBreakdownCard';
import './ProductionPage.css';

const STATUS_FILTERS = ['ALL', 'PENDING', 'ASSEMBLING', 'QC', 'FINISHED'];

// Visual style + the single allowed forward transition for each status.
const STATUS_META = {
  PENDING:    { color: '#94a3b8', bg: 'rgba(148,163,184,0.12)', border: 'rgba(148,163,184,0.35)', next: 'ASSEMBLING', nextLabel: 'Start Assembly' },
  ASSEMBLING: { color: '#60a5fa', bg: 'rgba(96,165,250,0.12)',  border: 'rgba(96,165,250,0.35)',  next: 'QC',         nextLabel: 'Send to QC' },
  QC:         { color: '#fbbf24', bg: 'rgba(251,191,36,0.12)',  border: 'rgba(251,191,36,0.35)',  next: 'FINISHED',   nextLabel: 'Mark Finished' },
  FINISHED:   { color: '#34d399', bg: 'rgba(52,211,153,0.12)',  border: 'rgba(52,211,153,0.35)',  next: null,         nextLabel: null },
};

function fmtDeadline(batch) {
  if (!batch.deadline) return { text: '—', cls: 'muted' };
  const label = new Date(batch.deadline + 'T00:00:00').toLocaleDateString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric',
  });
  if (batch.is_overdue) return { text: `${label} (overdue)`, cls: 'overdue' };
  if (batch.status !== 'FINISHED' && batch.days_until_deadline != null && batch.days_until_deadline <= 3) {
    return { text: `${label} (${batch.days_until_deadline}d)`, cls: 'soon' };
  }
  return { text: label, cls: '' };
}

export default function ProductionPage() {
  const user = useAuthStore((s) => s.user);
  const isAdmin = user?.role === 'Admin';

  const [kpis, setKpis] = useState({ active_batches: 0, finished_today: 0, units_produced_week: 0, overdue_batches: 0 });
  const [batches, setBatches] = useState([]);
  const [loading, setLoading] = useState(true);
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [search, setSearch] = useState('');
  const [advancingId, setAdvancingId] = useState(null);

  // Inventory + employees for the create/BOM dropdowns (loaded lazily on modal open).
  const [inventory, setInventory] = useState([]);
  const [employees, setEmployees] = useState([]);
  const [rawMaterials, setRawMaterials] = useState([]);

  // Modals
  const [showCreate, setShowCreate] = useState(false);
  const [showBom, setShowBom] = useState(false);
  const [showUniversal, setShowUniversal] = useState(false);
  const [costView, setCostView] = useState(null);  // BatchCostBreakdown to show

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [kRes, bRes] = await Promise.all([getProductionKpis(), getProductionBatches()]);
      if (kRes.success) setKpis(kRes.data);
      if (bRes.success) setBatches(Array.isArray(bRes.data) ? bRes.data : []);
      else toast.error(bRes.error || 'Failed to load production batches');
    } catch {
      toast.error('Network error while loading production data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  useEffect(() => {
    const handler = () => refresh();
    window.addEventListener('databaseUpdated', handler);
    return () => window.removeEventListener('databaseUpdated', handler);
  }, [refresh]);

  const ensureDropdownData = useCallback(async () => {
    try {
      const [inv, emp, raw] = await Promise.all([
        inventory.length ? Promise.resolve({ success: true, data: inventory }) : getData('inventory_items'),
        employees.length ? Promise.resolve({ success: true, data: employees }) : getData('hr_employees'),
        rawMaterials.length ? Promise.resolve({ success: true, data: rawMaterials }) : fetchRawMaterials(),
      ]);
      if (inv.success) setInventory(inv.data || []);
      if (emp.success) setEmployees((emp.data || []).filter((e) => e.is_active !== false));
      if (raw.success) setRawMaterials(raw.data || []);
    } catch {
      /* non-fatal — dropdowns just stay empty */
    }
  }, [inventory, employees, rawMaterials]);

  // -- Status advance ---------------------------------------------------------
  const advanceStatus = async (batch) => {
    const meta = STATUS_META[batch.status];
    if (!meta?.next) return;
    if (meta.next === 'FINISHED') {
      const ok = window.confirm(
        `Mark batch #${batch.batch_id} (${batch.quantity_to_produce}x ${batch.product_name}) as FINISHED?\n\n` +
        'This will deduct raw materials from inventory, add the finished goods, and book a Production expense. ' +
        'This cannot be undone.'
      );
      if (!ok) return;
    }
    setAdvancingId(batch.batch_id);
    try {
      const res = await updateBatchStatus(batch.batch_id, meta.next);
      if (res.success) {
        const d = res.data || {};
        if (meta.next === 'FINISHED' && d.production_cost != null) {
          toast.success(`Batch #${batch.batch_id} finished — ${d.finished_goods_added} units added, PKR ${d.production_cost} booked`);
          if (d.cost_breakdown) setCostView(d.cost_breakdown);  // show the costing summary
        } else {
          toast.success(`Batch #${batch.batch_id} → ${meta.next}`);
        }
        refresh();
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
      } else {
        toast.error(res.error || 'Status update failed');
      }
    } catch {
      toast.error('Network error during status update');
    } finally {
      setAdvancingId(null);
    }
  };

  // Fetch + show the stored cost breakdown for a FINISHED batch.
  const openBatchCost = async (batchId) => {
    const res = await getBatchCost(batchId);
    if (res.success && res.data) setCostView(res.data);
    else toast.error(res.error || 'No cost breakdown recorded for this batch yet.');
  };

  // -- Derived list -----------------------------------------------------------
  const filtered = useMemo(() => {
    let rows = batches;
    if (statusFilter !== 'ALL') rows = rows.filter((b) => b.status === statusFilter);
    const q = search.trim().toLowerCase();
    if (q) {
      rows = rows.filter((b) =>
        (b.product_name || '').toLowerCase().includes(q) ||
        (b.product_sku || '').toLowerCase().includes(q) ||
        (b.assigned_to_name || '').toLowerCase().includes(q) ||
        String(b.batch_id).includes(q)
      );
    }
    return rows;
  }, [batches, statusFilter, search]);

  const openCreate = () => { ensureDropdownData(); setShowCreate(true); };
  const openBom = () => { ensureDropdownData(); setShowBom(true); };

  const kpiCards = [
    { label: 'Active Batches', value: kpis.active_batches, icon: HiOutlineWrenchScrewdriver, color: '#60a5fa' },
    { label: 'Finished Today', value: kpis.finished_today, icon: HiOutlineCheckCircle, color: '#34d399' },
    { label: 'Units / 7 days', value: kpis.units_produced_week, icon: HiOutlineSparkles, color: '#a78bfa' },
    { label: 'Overdue', value: kpis.overdue_batches, icon: HiOutlineExclamationTriangle, color: '#f87171' },
  ];

  return (
    <div className="production-page fade-in">
      {/* Header */}
      <div className="production-header">
        <div>
          <h1 className="production-title">
            <HiOutlineWrenchScrewdriver className="production-title-icon" />
            Production &amp; Manufacturing
          </h1>
          <p className="production-subtitle">Plan batches, track assembly, and auto-sync inventory on completion</p>
        </div>
        <div className="production-header-actions">
          <button className="prod-btn prod-btn-ghost" onClick={refresh} title="Refresh">
            <HiOutlineArrowPath /> Refresh
          </button>
          {isAdmin && (
            <button className="prod-btn prod-btn-ghost" onClick={openBom}>
              <HiOutlineClipboardDocumentList /> Manage BOM
            </button>
          )}
          {isAdmin && (
            <button className="prod-btn prod-btn-ghost" onClick={() => setShowUniversal(true)}>
              <HiOutlineCog6Tooth /> Cost Config
            </button>
          )}
          {isAdmin && (
            <button className="prod-btn prod-btn-primary" onClick={openCreate}>
              <HiOutlinePlus /> New Batch
            </button>
          )}
        </div>
      </div>

      {/* KPI strip */}
      <div className="production-kpis">
        {kpiCards.map((k) => {
          const Icon = k.icon;
          return (
            <div className="prod-kpi-card card-static" key={k.label}>
              <div className="prod-kpi-icon" style={{ background: `${k.color}1f`, color: k.color }}>
                <Icon />
              </div>
              <div className="prod-kpi-meta">
                <span className="prod-kpi-value">{k.value}</span>
                <span className="prod-kpi-label">{k.label}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Filters */}
      <div className="prod-controls">
        <div className="prod-filter-pills">
          {STATUS_FILTERS.map((s) => (
            <button
              key={s}
              className={`prod-pill ${statusFilter === s ? 'active' : ''}`}
              onClick={() => setStatusFilter(s)}
            >
              {s === 'ALL' ? 'All' : s.charAt(0) + s.slice(1).toLowerCase()}
            </button>
          ))}
        </div>
        <div className="prod-search">
          <HiOutlineMagnifyingGlass className="prod-search-icon" />
          <input
            type="text"
            placeholder="Search product, SKU, assignee…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
      </div>

      {/* Batch table */}
      <div className="prod-table-card card-static">
        {loading ? (
          <div className="prod-state">
            <HiOutlineArrowPath className="spin" style={{ width: 24, height: 24 }} />
            <span>Loading production batches…</span>
          </div>
        ) : filtered.length === 0 ? (
          <div className="prod-state">
            <span className="prod-empty-icon">🏭</span>
            <p>No production batches{statusFilter !== 'ALL' ? ` with status ${statusFilter}` : ''}.</p>
            {isAdmin && <p className="prod-empty-sub">Create one with “New Batch” or the command bar above.</p>}
          </div>
        ) : (
          <div className="prod-table-wrap">
            <table className="prod-table">
              <thead>
                <tr>
                  <th style={{ width: 60 }}>#</th>
                  <th>Product</th>
                  <th style={{ textAlign: 'right' }}>Qty</th>
                  <th>Assigned To</th>
                  <th>Deadline</th>
                  <th style={{ textAlign: 'center' }}>Status</th>
                  {isAdmin && <th style={{ textAlign: 'center' }}>Action</th>}
                </tr>
              </thead>
              <tbody>
                {filtered.map((b) => {
                  const meta = STATUS_META[b.status] || STATUS_META.PENDING;
                  const dl = fmtDeadline(b);
                  return (
                    <tr key={b.batch_id}>
                      <td className="prod-cell-id">{b.batch_id}</td>
                      <td>
                        <div className="prod-product">
                          <span className="prod-product-name">{b.product_name}</span>
                          <span className="prod-product-sku">{b.product_sku}</span>
                        </div>
                      </td>
                      <td style={{ textAlign: 'right', fontWeight: 600 }}>
                        {b.quantity_to_produce}
                        <span className="prod-muted" style={{ fontWeight: 400, marginLeft: 4 }}>{b.unit_of_measure || 'pcs'}</span>
                      </td>
                      <td>{b.assigned_to_name || <span className="prod-muted">Unassigned</span>}</td>
                      <td><span className={`prod-deadline prod-deadline-${dl.cls}`}>{dl.text}</span></td>
                      <td style={{ textAlign: 'center' }}>
                        <span
                          className="prod-status-badge"
                          onClick={b.status === 'FINISHED' ? () => openBatchCost(b.batch_id) : undefined}
                          title={b.status === 'FINISHED' ? 'View cost breakdown' : undefined}
                          style={{
                            background: meta.bg, border: `1px solid ${meta.border}`, color: meta.color,
                            cursor: b.status === 'FINISHED' ? 'pointer' : 'default',
                          }}
                        >
                          <span className="prod-status-dot" style={{ background: meta.color }} />
                          {b.status}
                          {b.status === 'FINISHED' && ' 💰'}
                        </span>
                      </td>
                      {isAdmin && (
                        <td style={{ textAlign: 'center' }}>
                          {meta.next ? (
                            <button
                              className="prod-advance-btn"
                              onClick={() => advanceStatus(b)}
                              disabled={advancingId === b.batch_id}
                            >
                              {advancingId === b.batch_id
                                ? <HiOutlineArrowPath className="spin" />
                                : meta.nextLabel}
                            </button>
                          ) : (
                            <span className="prod-muted">—</span>
                          )}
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

      {showCreate && (
        <CreateBatchWizard
          inventory={inventory}
          employees={employees}
          rawMaterials={rawMaterials}
          refreshRaws={async () => {
            const r = await fetchRawMaterials();
            if (r.success) setRawMaterials(r.data || []);
          }}
          onClose={() => setShowCreate(false)}
          onCreated={() => { setShowCreate(false); refresh(); }}
        />
      )}

      {showBom && (
        <BomModal
          inventory={inventory}
          rawMaterials={rawMaterials}
          onClose={() => setShowBom(false)}
        />
      )}

      {showUniversal && (
        <UniversalCostConfigModal onClose={() => setShowUniversal(false)} />
      )}

      {costView && (
        <Modal isOpen onClose={() => setCostView(null)} title="Batch Cost Breakdown" size="md">
          <BatchCostBreakdownCard costBreakdown={costView} />
        </Modal>
      )}
    </div>
  );
}

// ===========================================================================
// Create Batch modal
// ===========================================================================
const skuSlug = (s) => ((s || '').replace(/[^A-Za-z0-9]/g, '').toUpperCase().slice(0, 6) || 'PROD') + '-001';
const dedupeSku = (list) => {
  const seen = new Map();
  for (const it of list || []) if (it.sku && !seen.has(it.sku)) seen.set(it.sku, it.item_name);
  return [...seen.entries()].map(([sku, name]) => ({ sku, name }));
};

// Inline "new vendor" mini-form (with email alerts) used inside the new-raw-material form.
function NewVendorInline({ onSaved, onCancel }) {
  const [f, setF] = useState({ name: '', contact_phone: '', contact_email: '', email_enabled: false, lead_time_days: 7 });
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setF((p) => ({ ...p, [k]: v }));
  const save = async () => {
    if (!f.name.trim()) { toast.error('Vendor name required'); return; }
    setBusy(true);
    try {
      const res = await createVendorFull({
        name: f.name.trim(),
        contact_phone: f.contact_phone.trim() || null,
        contact_email: f.contact_email.trim() || null,
        email_enabled: !!f.email_enabled && !!f.contact_email.trim(),
        lead_time_days: Number(f.lead_time_days) || 7,
      });
      if (res.success) { toast.success('Vendor created'); onSaved(f.name.trim()); }
      else toast.error(res.error || 'Failed to create vendor');
    } catch { toast.error('Network error while creating vendor'); }
    finally { setBusy(false); }
  };
  return (
    <div style={{ border: '1px solid rgba(255,255,255,0.12)', borderRadius: 8, padding: 10, marginTop: 6 }}>
      <div className="prod-field-row">
        <label className="prod-field"><span>Vendor Name *</span>
          <input value={f.name} onChange={(e) => set('name', e.target.value)} placeholder="e.g. Steel Co" /></label>
        <label className="prod-field"><span>Contact Phone</span>
          <input value={f.contact_phone} onChange={(e) => set('contact_phone', e.target.value)} placeholder="03xx…" /></label>
      </div>
      <div className="prod-field-row">
        <label className="prod-field"><span>Email</span>
          <input type="email" value={f.contact_email} onChange={(e) => set('contact_email', e.target.value)} placeholder="vendor@example.com" /></label>
        <label className="prod-field"><span>Lead Time (days)</span>
          <input type="number" min="1" value={f.lead_time_days} onChange={(e) => set('lead_time_days', e.target.value)} /></label>
      </div>
      <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: '#b9b8cf', margin: '4px 0' }}>
        <input type="checkbox" checked={f.email_enabled} onChange={(e) => set('email_enabled', e.target.checked)} disabled={!f.contact_email.trim()} />
        Enable email reorder alerts
      </label>
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        <button type="button" className="prod-btn prod-btn-ghost" onClick={onCancel} disabled={busy}>Cancel</button>
        <button type="button" className="prod-btn prod-btn-primary" onClick={save} disabled={busy}>Save Vendor</button>
      </div>
    </div>
  );
}

// Inline "add new raw material" form (used from Step 2).
function NewRawMaterialForm({ vendors, onDone, onCancel }) {
  const [f, setF] = useState({ item_name: '', sku: '', quantity: 0, unit_of_measure: 'pcs', unit_cost: 0, supplier: '', lead_time_days: '' });
  const [newVendor, setNewVendor] = useState(false);
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setF((p) => ({ ...p, [k]: v }));
  const save = async () => {
    if (!f.item_name.trim()) { toast.error('Material name required'); return; }
    setBusy(true);
    try {
      const res = await createRawMaterial({
        item_name: f.item_name.trim(),
        sku: f.sku.trim() || null,
        quantity: Number(f.quantity) || 0,
        unit_of_measure: f.unit_of_measure || 'pcs',
        unit_cost: Number(f.unit_cost) || 0,
        supplier: f.supplier.trim() || null,
        lead_time_days: f.lead_time_days === '' ? null : Number(f.lead_time_days),
      });
      if (res.success && (res.data?.ok ?? true)) { toast.success('Raw material added'); onDone(); }
      else toast.error(res.data?.message || res.error || 'Failed to add raw material');
    } catch { toast.error('Network error while adding raw material'); }
    finally { setBusy(false); }
  };
  return (
    <div style={{ border: '1px solid rgba(175,169,236,0.3)', borderRadius: 10, padding: 12, marginTop: 8, background: 'rgba(83,74,183,0.06)' }}>
      <div style={{ fontWeight: 600, marginBottom: 8, color: '#AFA9EC' }}>New Raw Material</div>
      <div className="prod-field-row">
        <label className="prod-field"><span>Material Name *</span>
          <input value={f.item_name} onChange={(e) => set('item_name', e.target.value)} placeholder="e.g. Steel Sheet" /></label>
        <label className="prod-field"><span>SKU (auto if blank)</span>
          <input value={f.sku} onChange={(e) => set('sku', e.target.value)} placeholder="RM-…" /></label>
      </div>
      <div className="prod-field-row">
        <label className="prod-field"><span>Quantity in stock</span>
          <input type="number" min="0" value={f.quantity} onChange={(e) => set('quantity', e.target.value)} /></label>
        <div className="prod-field"><UnitSelect value={f.unit_of_measure} onChange={(u) => set('unit_of_measure', u)} label="Unit" /></div>
        <label className="prod-field"><span>Unit Cost (Rs.)</span>
          <input type="number" min="0" step="0.01" value={f.unit_cost} onChange={(e) => set('unit_cost', e.target.value)} /></label>
      </div>
      <div style={{ marginTop: 4 }}>
        <span style={{ fontSize: 12, color: '#888780' }}>Supplier / Vendor</span>
        {!newVendor ? (
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select className="prod-select" value={f.supplier} onChange={(e) => set('supplier', e.target.value)} style={{ flex: 1 }}>
              <option value="">— None —</option>
              {(vendors || []).map((v) => <option key={v.vendor_id} value={v.name}>{v.name}</option>)}
            </select>
            <button type="button" className="prod-btn prod-btn-ghost" onClick={() => setNewVendor(true)}>+ New Vendor</button>
          </div>
        ) : (
          <NewVendorInline onSaved={(name) => { set('supplier', name); setNewVendor(false); }} onCancel={() => setNewVendor(false)} />
        )}
      </div>
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', marginTop: 10 }}>
        <button type="button" className="prod-btn prod-btn-ghost" onClick={onCancel} disabled={busy}>Cancel</button>
        <button type="button" className="prod-btn prod-btn-primary" onClick={save} disabled={busy}>Save Material</button>
      </div>
    </div>
  );
}

// ===========================================================================
// 3-step batch creation wizard: Product → BOM → Details + cost preview
// ===========================================================================
function CreateBatchWizard({ inventory, employees, rawMaterials, refreshRaws, onClose, onCreated }) {
  const [step, setStep] = useState(1);
  const [busy, setBusy] = useState(false);

  // Step 1 — product
  const [mode, setMode] = useState('existing');
  const [productSku, setProductSku] = useState('');
  const [newName, setNewName] = useState('');
  const [newSku, setNewSku] = useState('');
  const [newUnit, setNewUnit] = useState('pcs');
  const [product, setProduct] = useState(null); // { sku, name }

  // Step 2 — BOM
  const [bomItems, setBomItems] = useState([]);
  const [bomLoading, setBomLoading] = useState(false);
  const [addRawSku, setAddRawSku] = useState('');
  const [addQty, setAddQty] = useState('');
  const [addUnit, setAddUnit] = useState('pcs');
  const [showNewRaw, setShowNewRaw] = useState(false);
  const [vendors, setVendors] = useState([]);

  // Step 3 — details + cost
  const [qty, setQty] = useState('');
  const [assignedTo, setAssignedTo] = useState('');
  const [deadline, setDeadline] = useState('');
  const [notes, setNotes] = useState('');
  const [costConfig, setCostConfig] = useState(null);
  const [showCostModal, setShowCostModal] = useState(false);
  // Per-batch cost override (blank = inherit product/universal config)
  const [batchOverride, setBatchOverride] = useState({
    direct_labor_per_unit: '', moh_per_unit: '', sga_per_unit: '',
    logistics_per_unit: '', target_margin_pct: '', fixed_selling_price: '',
  });

  const skuOptions = useMemo(() => dedupeSku(inventory), [inventory]);
  const rawOptions = useMemo(() => dedupeSku(rawMaterials), [rawMaterials]);

  useEffect(() => { getVendors().then((r) => { if (r.success) setVendors(r.data || []); }); }, []);
  useEffect(() => { if (mode === 'new' && newName) setNewSku(skuSlug(newName)); }, [newName, mode]);

  const loadBom = useCallback(async (sku) => {
    setBomLoading(true);
    try {
      const r = await getBomItems();
      setBomItems(r.success ? (r.data?.[sku]?.items || []) : []);
    } finally { setBomLoading(false); }
  }, []);

  const loadCostConfig = useCallback(async (sku) => {
    const r = await getCostConfig(sku);
    if (r.success) setCostConfig(r.data);
  }, []);

  const hasRealCost = costConfig && (
    (costConfig.direct_labor_per_unit || 0) + (costConfig.moh_per_unit || 0) +
    (costConfig.sga_per_unit || 0) + (costConfig.logistics_per_unit || 0) > 0 ||
    (costConfig.fixed_selling_price || 0) > 0
  );

  const next = async () => {
    if (step === 1) {
      if (mode === 'existing') {
        if (!productSku) { toast.error('Select a product'); return; }
        const name = skuOptions.find((o) => o.sku === productSku)?.name || productSku;
        setProduct({ sku: productSku, name });
        setStep(2); loadBom(productSku);
      } else {
        if (!newName.trim() || !newSku.trim()) { toast.error('Product name and SKU are required'); return; }
        setBusy(true);
        try {
          const res = await createInventoryProduct({ item_name: newName.trim(), sku: newSku.trim(), unit_of_measure: newUnit });
          if (res.success && (res.data?.ok ?? true)) {
            toast.success('Product created');
            window.dispatchEvent(new CustomEvent('databaseUpdated'));
            setProduct({ sku: newSku.trim(), name: newName.trim() });
            setStep(2); loadBom(newSku.trim());
          } else { toast.error(res.data?.message || res.error || 'Failed to create product'); }
        } catch { toast.error('Network error while creating product'); }
        finally { setBusy(false); }
      }
    } else if (step === 2) {
      setStep(3); loadCostConfig(product.sku);
    }
  };

  const addMaterial = async () => {
    if (!addRawSku || !addQty) { toast.error('Pick a material and quantity'); return; }
    const qpu = parseFloat(addQty);
    if (!qpu || qpu <= 0) { toast.error('Quantity must be greater than 0'); return; }
    const res = await createBomItem({
      finished_product_sku: product.sku, raw_material_sku: addRawSku,
      quantity_per_unit: qpu, unit_of_measure: addUnit || 'pcs',
    });
    if (res.success) { toast.success('Material added'); setAddRawSku(''); setAddQty(''); loadBom(product.sku); }
    else toast.error(res.error || 'Failed to add material');
  };

  const createBatch = async () => {
    const q = parseInt(qty, 10);
    if (!q || q <= 0) { toast.error('Quantity must be greater than 0'); return; }
    setBusy(true);
    try {
      // Build a cost_override from any non-empty batch override fields.
      const overrideEntries = Object.entries(batchOverride)
        .filter(([, v]) => v !== '' && v !== null && v !== undefined)
        .map(([k, v]) => [k, parseFloat(v)])
        .filter(([, v]) => !Number.isNaN(v));
      const cost_override = overrideEntries.length ? Object.fromEntries(overrideEntries) : null;

      const res = await createProductionBatch({
        product_sku: product.sku, quantity_to_produce: q,
        assigned_to_id: assignedTo ? parseInt(assignedTo, 10) : null,
        deadline: deadline || null, notes: notes.trim() || null,
        ...(cost_override ? { cost_override } : {}),
      });
      if (res.success) { toast.success('Production batch created'); onCreated(); }
      else toast.error(res.error || 'Failed to create batch');
    } catch { toast.error('Network error while creating batch'); }
    finally { setBusy(false); }
  };

  const footer = (
    <>
      {step > 1
        ? <button className="prod-btn prod-btn-ghost" onClick={() => setStep(step - 1)} disabled={busy}>← Back</button>
        : <button className="prod-btn prod-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>}
      {step < 3
        ? <button className="prod-btn prod-btn-primary" onClick={next} disabled={busy}>Next →</button>
        : <button className="prod-btn prod-btn-primary" onClick={createBatch} disabled={busy}>{busy ? 'Creating…' : 'Create Batch'}</button>}
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title={`New Production Batch — Step ${step} of 3`} footer={footer} size="lg">
      {/* Step indicator */}
      <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
        {['Product', 'Bill of Materials', 'Details & Cost'].map((s, i) => (
          <div key={s} style={{
            flex: 1, textAlign: 'center', padding: '6px 4px', borderRadius: 8, fontSize: 12,
            background: step === i + 1 ? '#534AB7' : 'rgba(255,255,255,0.05)',
            color: step === i + 1 ? '#fff' : '#888780', fontWeight: step === i + 1 ? 700 : 400,
          }}>{i + 1}. {s}</div>
        ))}
      </div>

      {step === 1 && (
        <div className="prod-form">
          <div style={{ display: 'flex', gap: 16, marginBottom: 8 }}>
            {['existing', 'new'].map((m) => (
              <label key={m} style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer', color: '#b9b8cf' }}>
                <input type="radio" checked={mode === m} onChange={() => setMode(m)} />
                {m === 'existing' ? 'Existing Product' : 'New Product'}
              </label>
            ))}
          </div>
          {mode === 'existing' ? (
            <label className="prod-field"><span>Product *</span>
              <select value={productSku} onChange={(e) => setProductSku(e.target.value)}>
                <option value="">— Select a product —</option>
                {skuOptions.map((o) => <option key={o.sku} value={o.sku}>{o.name} ({o.sku})</option>)}
              </select>
            </label>
          ) : (
            <>
              <div className="prod-field-row">
                <label className="prod-field"><span>Product Name *</span>
                  <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="e.g. Office Chair" /></label>
                <label className="prod-field"><span>Product SKU *</span>
                  <input value={newSku} onChange={(e) => setNewSku(e.target.value)} placeholder="auto from name" /></label>
              </div>
              <div className="prod-field" style={{ maxWidth: 200 }}>
                <UnitSelect value={newUnit} onChange={setNewUnit} label="Unit of Measure" />
              </div>
              <p className="prod-muted" style={{ fontSize: 12 }}>This creates the product in Inventory with quantity 0.</p>
            </>
          )}
        </div>
      )}

      {step === 2 && (
        <div className="prod-form">
          <div style={{ fontSize: 13, color: '#AFA9EC', marginBottom: 6 }}>
            Bill of Materials for <strong>{product?.name}</strong> ({product?.sku})
          </div>
          {bomLoading ? <div className="prod-state"><HiOutlineArrowPath className="spin" /> Loading…</div> : (
            bomItems.length === 0 ? (
              <p className="prod-muted" style={{ fontSize: 13 }}>No materials yet. Add at least one so cost + FINISHED automation work.</p>
            ) : (
              <table className="prod-bom-table" style={{ marginBottom: 8 }}>
                <thead><tr><th>Raw Material</th><th style={{ textAlign: 'right' }}>Qty / unit</th><th style={{ textAlign: 'right' }}>Ext. Cost</th></tr></thead>
                <tbody>
                  {bomItems.map((it) => (
                    <tr key={it.bom_id}>
                      <td>{it.raw_material_name} <span className="prod-muted">{it.raw_material_sku}</span></td>
                      <td style={{ textAlign: 'right' }}>{it.quantity_per_unit} {it.unit_of_measure || 'pcs'}</td>
                      <td style={{ textAlign: 'right' }}>PKR {it.extended_cost_per_unit}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          )}
          {/* add material row */}
          <div className="prod-field-row" style={{ alignItems: 'flex-end' }}>
            <label className="prod-field" style={{ flex: 2 }}><span>Raw Material</span>
              <select value={addRawSku} onChange={(e) => setAddRawSku(e.target.value)}>
                <option value="">— Select —</option>
                {rawOptions.map((o) => <option key={o.sku} value={o.sku}>{o.name} ({o.sku})</option>)}
              </select>
            </label>
            <label className="prod-field" style={{ maxWidth: 110 }}><span>Qty / unit</span>
              <input type="number" min="0" step="0.001" value={addQty} onChange={(e) => setAddQty(e.target.value)} /></label>
            <div className="prod-field" style={{ maxWidth: 140 }}><UnitSelect value={addUnit} onChange={setAddUnit} label="Unit" /></div>
            <button type="button" className="prod-btn prod-btn-primary" onClick={addMaterial}>Add</button>
          </div>
          {!showNewRaw
            ? <button type="button" className="prod-btn prod-btn-ghost" onClick={() => setShowNewRaw(true)}>+ Add New Raw Material</button>
            : <NewRawMaterialForm vendors={vendors} onCancel={() => setShowNewRaw(false)}
                onDone={async () => { setShowNewRaw(false); await refreshRaws?.(); }} />}
        </div>
      )}

      {step === 3 && (
        <div className="prod-form">
          <div className="prod-field-row">
            <label className="prod-field"><span>Quantity to Produce *</span>
              <input type="number" min="1" value={qty} onChange={(e) => setQty(e.target.value)} placeholder="e.g. 50" /></label>
            <label className="prod-field"><span>Deadline</span>
              <input type="date" value={deadline} onChange={(e) => setDeadline(e.target.value)} /></label>
          </div>
          <label className="prod-field"><span>Assign To</span>
            <select value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)}>
              <option value="">— Unassigned —</option>
              {employees.map((emp) => <option key={emp.employee_id} value={emp.employee_id}>{emp.full_name}{emp.department ? ` · ${emp.department}` : ''}</option>)}
            </select>
          </label>
          <label className="prod-field"><span>Notes</span>
            <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Optional notes…" /></label>

          <div style={{ marginTop: 6, padding: 12, borderRadius: 10, border: '1px solid rgba(255,255,255,0.1)', background: 'rgba(255,255,255,0.03)' }}>
            {hasRealCost ? (
              <div style={{ fontSize: 13 }}>
                <div style={{ color: '#AFA9EC', fontWeight: 600, marginBottom: 4 }}>Cost config set</div>
                <div className="prod-muted">Total/unit Rs. {(
                  (costConfig.direct_labor_per_unit || 0) + (costConfig.moh_per_unit || 0) +
                  (costConfig.sga_per_unit || 0) + (costConfig.logistics_per_unit || 0)
                ).toFixed(2)} + materials · target margin {costConfig.target_margin_pct}% </div>
                <button type="button" className="prod-btn prod-btn-ghost" style={{ marginTop: 6 }} onClick={() => setShowCostModal(true)}>Edit Cost Config</button>
              </div>
            ) : (
              <div style={{ fontSize: 13 }}>
                <div style={{ color: '#fbbf24', marginBottom: 6 }}>⚠️ Cost config not set — default 0% overhead applied.</div>
                <button type="button" className="prod-btn prod-btn-primary" onClick={() => setShowCostModal(true)}>Set Cost Config</button>
              </div>
            )}
          </div>

          {/* Per-batch cost override — applies to THIS batch only */}
          <details style={{ marginTop: 12 }}>
            <summary style={{ cursor: 'pointer', color: '#AFA9EC', fontWeight: 600 }}>
              ⚙️ Override cost config for this batch (optional)
            </summary>
            <div style={{ marginTop: 10, padding: 14, background: 'rgba(83,74,183,0.08)', borderRadius: 8, border: '1px solid rgba(83,74,183,0.2)' }}>
              <p style={{ color: '#888780', fontSize: 12, margin: '0 0 12px' }}>
                Leave blank to use the product / universal cost config. Values here apply to THIS batch only.
              </p>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                {[
                  ['direct_labor_per_unit', 'Direct Labor / unit (Rs.)'],
                  ['moh_per_unit', 'Mfg Overhead (MOH) / unit (Rs.)'],
                  ['sga_per_unit', 'SG&A / unit (Rs.)'],
                  ['logistics_per_unit', 'Logistics / unit (Rs.)'],
                  ['target_margin_pct', 'Target Margin (%)'],
                  ['fixed_selling_price', 'Fixed Selling Price (Rs.) — optional'],
                ].map(([key, label]) => (
                  <div key={key}>
                    <label style={{ fontSize: 12, color: '#888780' }}>{label}</label>
                    <input
                      type="number" step="0.01" min="0"
                      placeholder={
                        key === 'fixed_selling_price'
                          ? 'Leave blank to use formula'
                          : `Default: ${costConfig?.[key] ?? 0}`
                      }
                      value={batchOverride[key]}
                      onChange={(e) => setBatchOverride((p) => ({ ...p, [key]: e.target.value }))}
                      style={{ width: '100%', padding: '8px 10px', borderRadius: 8, marginTop: 4,
                        background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.14)', color: '#e8e8f0' }}
                    />
                  </div>
                ))}
              </div>
            </div>
          </details>
        </div>
      )}

      {showCostModal && (
        <ProductCostConfigModal
          productSku={product.sku}
          productName={product.name}
          onSave={(cfg) => { setCostConfig(cfg); setShowCostModal(false); }}
          onClose={() => setShowCostModal(false)}
        />
      )}
    </Modal>
  );
}

// ===========================================================================
// Universal Cost Config modal — global defaults for all products
// ===========================================================================
function UniversalCostConfigModal({ onClose }) {
  const [form, setForm] = useState({
    direct_labor_per_unit: '', moh_per_unit: '', sga_per_unit: '',
    logistics_per_unit: '', target_margin_pct: '',
  });
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setForm((p) => ({ ...p, [k]: v }));

  useEffect(() => {
    getUniversalCostConfig().then((r) => {
      if (r.success && r.data) {
        setForm({
          direct_labor_per_unit: r.data.direct_labor_per_unit ?? 0,
          moh_per_unit: r.data.moh_per_unit ?? 0,
          sga_per_unit: r.data.sga_per_unit ?? 0,
          logistics_per_unit: r.data.logistics_per_unit ?? 0,
          target_margin_pct: r.data.target_margin_pct ?? 30,
        });
      }
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  const num = (v) => { const n = parseFloat(v); return Number.isNaN(n) ? 0 : n; };
  const totalCost = num(form.direct_labor_per_unit) + num(form.moh_per_unit) +
    num(form.sga_per_unit) + num(form.logistics_per_unit);
  const sellPrice = totalCost * (1 + num(form.target_margin_pct) / 100);

  const save = async () => {
    setBusy(true);
    try {
      const res = await updateUniversalCostConfig({
        direct_labor_per_unit: num(form.direct_labor_per_unit),
        moh_per_unit: num(form.moh_per_unit),
        sga_per_unit: num(form.sga_per_unit),
        logistics_per_unit: num(form.logistics_per_unit),
        target_margin_pct: num(form.target_margin_pct),
      });
      if (res.success) { toast.success('Universal cost config saved'); onClose(); }
      else toast.error(res.error || 'Failed to save');
    } catch { toast.error('Network error while saving'); }
    finally { setBusy(false); }
  };

  const footer = (
    <>
      <button className="prod-btn prod-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="prod-btn prod-btn-primary" onClick={save} disabled={busy || loading}>
        {busy ? 'Saving…' : 'Save Universal Config'}
      </button>
    </>
  );

  const fields = [
    ['direct_labor_per_unit', 'Direct Labor / unit (Rs.)'],
    ['moh_per_unit', 'Mfg Overhead (MOH) / unit (Rs.)'],
    ['sga_per_unit', 'SG&A / unit (Rs.)'],
    ['logistics_per_unit', 'Logistics / unit (Rs.)'],
    ['target_margin_pct', 'Target Margin (%)'],
  ];

  return (
    <Modal isOpen onClose={onClose} title="⚙️ Universal Cost Config" footer={footer} size="md">
      <p className="prod-muted" style={{ fontSize: 13, marginTop: 0 }}>
        These defaults apply to any product without its own cost config. Per-product and per-batch
        settings override them.
      </p>
      {loading ? (
        <div className="prod-state"><HiOutlineArrowPath className="spin" /> Loading…</div>
      ) : (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            {fields.map(([key, label]) => (
              <label key={key} className="prod-field">
                <span>{label}</span>
                <input type="number" step="0.01" min="0" value={form[key]}
                  onChange={(e) => set(key, e.target.value)} />
              </label>
            ))}
          </div>
          <div style={{ marginTop: 14, padding: 12, borderRadius: 8, background: 'rgba(83,74,183,0.08)', border: '1px solid rgba(83,74,183,0.2)', fontSize: 13, color: '#b9b8cf' }}>
            Conversion &amp; overhead total <strong style={{ color: '#e0dff5' }}>Rs. {totalCost.toFixed(2)}</strong> / unit
            (before materials). At {num(form.target_margin_pct)}% margin, selling price ≈{' '}
            <strong style={{ color: '#5DCAA5' }}>Rs. {sellPrice.toFixed(2)}</strong> / unit + material cost.
          </div>
        </>
      )}
    </Modal>
  );
}

// ===========================================================================
// BOM management modal
// ===========================================================================
function BomModal({ inventory, rawMaterials, onClose }) {
  const [grouped, setGrouped] = useState({});
  const [loading, setLoading] = useState(true);
  const [finishedSku, setFinishedSku] = useState('');
  const [rawSku, setRawSku] = useState('');
  const [qtyPerUnit, setQtyPerUnit] = useState('');
  const [bomUnit, setBomUnit] = useState('pcs');
  const [busy, setBusy] = useState(false);

  const dedupe = (list) => {
    const seen = new Map();
    for (const it of list || []) {
      if (it.sku && !seen.has(it.sku)) seen.set(it.sku, it.item_name);
    }
    return [...seen.entries()].map(([sku, name]) => ({ sku, name }));
  };
  // Finished products come from inventory_items; raw materials from the raw_materials table.
  const finishedOptions = useMemo(() => dedupe(inventory), [inventory]);
  const rawOptions = useMemo(() => dedupe(rawMaterials), [rawMaterials]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await getBomItems();
      if (res.success) setGrouped(res.data || {});
      else toast.error(res.error || 'Failed to load BOM rules');
    } catch {
      toast.error('Network error while loading BOM');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  // When the raw material changes, default the BOM unit to that material's own unit.
  useEffect(() => {
    if (!rawSku) return;
    const rm = (rawMaterials || []).find((r) => r.sku === rawSku);
    if (rm?.unit_of_measure) setBomUnit(rm.unit_of_measure);
  }, [rawSku, rawMaterials]);

  const addRule = async (e) => {
    e.preventDefault();
    if (!finishedSku || !rawSku) { toast.error('Select both products'); return; }
    if (finishedSku === rawSku) { toast.error('A product cannot be its own raw material'); return; }
    const qpu = parseFloat(qtyPerUnit);
    if (!qpu || qpu <= 0) { toast.error('Quantity per unit must be greater than 0'); return; }
    setBusy(true);
    try {
      const res = await createBomItem({
        finished_product_sku: finishedSku,
        raw_material_sku: rawSku,
        quantity_per_unit: qpu,
        unit_of_measure: bomUnit || 'pcs',
      });
      if (res.success) {
        toast.success('BOM rule added');
        setRawSku('');
        setQtyPerUnit('');
        setBomUnit('pcs');
        load();
      } else {
        toast.error(res.error || 'Failed to add BOM rule');
      }
    } catch {
      toast.error('Network error while adding BOM rule');
    } finally {
      setBusy(false);
    }
  };

  const removeRule = async (bomId) => {
    if (!window.confirm('Delete this BOM rule?')) return;
    try {
      const res = await deleteBomItem(bomId);
      if (res.success) { toast.success('BOM rule deleted'); load(); }
      else toast.error(res.error || 'Failed to delete BOM rule');
    } catch {
      toast.error('Network error while deleting BOM rule');
    }
  };

  const groups = Object.values(grouped);

  return (
    <Modal isOpen onClose={onClose} title="Bill of Materials" size="lg">
      <div className="prod-bom">
        {/* Add rule */}
        <form className="prod-bom-add" onSubmit={addRule}>
          <div className="prod-bom-add-grid">
            <label className="prod-field">
              <span>Finished Product</span>
              <select value={finishedSku} onChange={(e) => setFinishedSku(e.target.value)}>
                <option value="">— Select —</option>
                {finishedOptions.map((o) => <option key={o.sku} value={o.sku}>{o.name} ({o.sku})</option>)}
              </select>
            </label>
            <label className="prod-field">
              <span>Raw Material</span>
              <select value={rawSku} onChange={(e) => setRawSku(e.target.value)}>
                <option value="">— Select —</option>
                {rawOptions.length === 0 && <option value="" disabled>No raw materials yet — add some first</option>}
                {rawOptions.map((o) => <option key={o.sku} value={o.sku}>{o.name} ({o.sku})</option>)}
              </select>
            </label>
            <label className="prod-field" style={{ maxWidth: 130 }}>
              <span>Qty / finished unit</span>
              <input type="number" min="0" step="0.001" value={qtyPerUnit}
                onChange={(e) => setQtyPerUnit(e.target.value)} placeholder="e.g. 4" />
            </label>
            <div className="prod-field" style={{ maxWidth: 150 }}>
              <UnitSelect value={bomUnit} onChange={setBomUnit} label="Unit" />
            </div>
            <button type="submit" className="prod-btn prod-btn-primary prod-bom-add-btn" disabled={busy}>
              {busy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePlus />} Add
            </button>
          </div>
        </form>

        {/* Existing rules grouped by finished product */}
        {loading ? (
          <div className="prod-state"><HiOutlineArrowPath className="spin" /> <span>Loading…</span></div>
        ) : groups.length === 0 ? (
          <div className="prod-state">
            <span className="prod-empty-icon">📋</span>
            <p>No BOM rules defined yet.</p>
            <p className="prod-empty-sub">A finished product needs at least one rule before a batch can be marked FINISHED.</p>
          </div>
        ) : (
          <div className="prod-bom-groups">
            {groups.map((g) => (
              <div className="prod-bom-group" key={g.finished_product_sku}>
                <div className="prod-bom-group-head">
                  <span className="prod-bom-group-name">{g.finished_product_name}</span>
                  <span className="prod-bom-group-sku">{g.finished_product_sku}</span>
                  <span className="prod-bom-group-cost">Cost/unit: PKR {g.total_cost_per_unit}</span>
                </div>
                <table className="prod-bom-table">
                  <thead>
                    <tr>
                      <th>Raw Material</th>
                      <th style={{ textAlign: 'right' }}>Qty / Unit</th>
                      <th style={{ textAlign: 'right' }}>Unit Cost</th>
                      <th style={{ textAlign: 'right' }}>Ext. Cost</th>
                      <th style={{ width: 44 }} />
                    </tr>
                  </thead>
                  <tbody>
                    {g.items.map((it) => (
                      <tr key={it.bom_id}>
                        <td>
                          <span className="prod-bom-raw-name">{it.raw_material_name}</span>
                          <span className="prod-bom-raw-sku">{it.raw_material_sku}</span>
                        </td>
                        <td style={{ textAlign: 'right' }}>
                          {it.quantity_per_unit}
                          <span className="prod-muted" style={{ marginLeft: 4 }}>{it.unit_of_measure || 'pcs'}</span>
                        </td>
                        <td style={{ textAlign: 'right' }}>PKR {it.raw_material_unit_cost}</td>
                        <td style={{ textAlign: 'right' }}>PKR {it.extended_cost_per_unit}</td>
                        <td style={{ textAlign: 'center' }}>
                          <button className="prod-bom-del" onClick={() => removeRule(it.bom_id)} title="Delete rule">
                            <HiOutlineTrash />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        )}
      </div>
    </Modal>
  );
}
