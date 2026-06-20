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
  HiOutlinePaperAirplane,
  HiOutlineMagnifyingGlass,
  HiOutlineCheckCircle,
  HiOutlineClipboardDocumentList,
  HiOutlineExclamationTriangle,
  HiOutlineTrash,
  HiXMark,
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
  sendChat,
  confirmAction,
} from '@/services/api';
import useAuthStore from '@/stores/authStore';
import Modal from '@/components/UI/Modal';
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

  // NLP command bar
  const [nlpText, setNlpText] = useState('');
  const [nlpBusy, setNlpBusy] = useState(false);
  const [pendingAction, setPendingAction] = useState(null); // { action_type, payload, preview_text }

  // Modals
  const [showCreate, setShowCreate] = useState(false);
  const [showBom, setShowBom] = useState(false);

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

  // -- NLP command bar --------------------------------------------------------
  const handleNlp = async (e) => {
    e.preventDefault();
    const text = nlpText.trim();
    if (!text || nlpBusy) return;
    setNlpBusy(true);
    setPendingAction(null);
    try {
      const res = await sendChat(text);
      if (!res.success) {
        toast.error(res.error || 'Assistant unavailable');
        return;
      }
      const data = res.data || {};
      if (data.pending_action && data.pending_action.action_type === 'create_production_batch') {
        setPendingAction(data.pending_action);
      } else {
        // Any other intent → just surface the assistant's text reply.
        toast(data.response || 'No production order detected in that message.', { icon: '💬', duration: 5000 });
      }
    } catch {
      toast.error('Network error talking to the assistant');
    } finally {
      setNlpBusy(false);
    }
  };

  const confirmPending = async () => {
    if (!pendingAction) return;
    setNlpBusy(true);
    try {
      const res = await confirmAction(pendingAction);
      if (res.success) {
        const msg = res.data?.message || 'Production batch created.';
        toast.success(msg);
        setPendingAction(null);
        setNlpText('');
        refresh();
      } else {
        toast.error(res.error || 'Failed to create batch');
      }
    } catch {
      toast.error('Network error while creating batch');
    } finally {
      setNlpBusy(false);
    }
  };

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

      {/* NLP command bar */}
      <div className="prod-nlp card-static">
        <form className="prod-nlp-form" onSubmit={handleNlp}>
          <HiOutlineSparkles className="prod-nlp-spark" />
          <input
            type="text"
            className="prod-nlp-input"
            placeholder='Try: "Assign Ahmed to produce 50 Office Chairs by 2026-07-01"'
            value={nlpText}
            onChange={(e) => setNlpText(e.target.value)}
            disabled={nlpBusy}
          />
          <button type="submit" className="prod-btn prod-btn-primary" disabled={nlpBusy || !nlpText.trim()}>
            {nlpBusy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePaperAirplane />}
            <span>Parse</span>
          </button>
        </form>

        {pendingAction && (
          <div className="prod-pending">
            <pre className="prod-pending-preview">{pendingAction.preview_text}</pre>
            <div className="prod-pending-actions">
              <button className="prod-btn prod-btn-ghost" onClick={() => setPendingAction(null)} disabled={nlpBusy}>
                <HiXMark /> Cancel
              </button>
              <button className="prod-btn prod-btn-primary" onClick={confirmPending} disabled={nlpBusy}>
                <HiOutlineCheckCircle /> Confirm &amp; Create
              </button>
            </div>
          </div>
        )}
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
                      <td style={{ textAlign: 'right', fontWeight: 600 }}>{b.quantity_to_produce}</td>
                      <td>{b.assigned_to_name || <span className="prod-muted">Unassigned</span>}</td>
                      <td><span className={`prod-deadline prod-deadline-${dl.cls}`}>{dl.text}</span></td>
                      <td style={{ textAlign: 'center' }}>
                        <span
                          className="prod-status-badge"
                          style={{ background: meta.bg, border: `1px solid ${meta.border}`, color: meta.color }}
                        >
                          <span className="prod-status-dot" style={{ background: meta.color }} />
                          {b.status}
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
        <CreateBatchModal
          inventory={inventory}
          employees={employees}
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
    </div>
  );
}

// ===========================================================================
// Create Batch modal
// ===========================================================================
function CreateBatchModal({ inventory, employees, onClose, onCreated }) {
  const [productSku, setProductSku] = useState('');
  const [qty, setQty] = useState('');
  const [assignedTo, setAssignedTo] = useState('');
  const [deadline, setDeadline] = useState('');
  const [notes, setNotes] = useState('');
  const [busy, setBusy] = useState(false);

  // Unique SKUs (inventory can have multiple batch rows per SKU).
  const skuOptions = useMemo(() => {
    const seen = new Map();
    for (const it of inventory) {
      if (it.sku && !seen.has(it.sku)) seen.set(it.sku, it.item_name);
    }
    return [...seen.entries()].map(([sku, name]) => ({ sku, name }));
  }, [inventory]);

  const submit = async (e) => {
    e.preventDefault();
    if (!productSku) { toast.error('Select a product'); return; }
    const q = parseInt(qty, 10);
    if (!q || q <= 0) { toast.error('Quantity must be greater than 0'); return; }
    setBusy(true);
    try {
      const res = await createProductionBatch({
        product_sku: productSku,
        quantity_to_produce: q,
        assigned_to_id: assignedTo ? parseInt(assignedTo, 10) : null,
        deadline: deadline || null,
        notes: notes.trim() || null,
      });
      if (res.success) {
        toast.success('Production batch created');
        onCreated();
      } else {
        toast.error(res.error || 'Failed to create batch');
      }
    } catch {
      toast.error('Network error while creating batch');
    } finally {
      setBusy(false);
    }
  };

  const footer = (
    <>
      <button className="prod-btn prod-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="prod-btn prod-btn-primary" onClick={submit} disabled={busy} form="create-batch-form">
        {busy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePlus />} Create Batch
      </button>
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title="New Production Batch" footer={footer} size="md">
      <form id="create-batch-form" className="prod-form" onSubmit={submit}>
        <label className="prod-field">
          <span>Product *</span>
          <select value={productSku} onChange={(e) => setProductSku(e.target.value)} required>
            <option value="">— Select a product —</option>
            {skuOptions.map((o) => (
              <option key={o.sku} value={o.sku}>{o.name} ({o.sku})</option>
            ))}
          </select>
        </label>

        <div className="prod-field-row">
          <label className="prod-field">
            <span>Quantity *</span>
            <input type="number" min="1" value={qty} onChange={(e) => setQty(e.target.value)} placeholder="e.g. 50" required />
          </label>
          <label className="prod-field">
            <span>Deadline</span>
            <input type="date" value={deadline} onChange={(e) => setDeadline(e.target.value)} />
          </label>
        </div>

        <label className="prod-field">
          <span>Assign To</span>
          <select value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)}>
            <option value="">— Unassigned —</option>
            {employees.map((emp) => (
              <option key={emp.employee_id} value={emp.employee_id}>
                {emp.full_name}{emp.department ? ` · ${emp.department}` : ''}
              </option>
            ))}
          </select>
        </label>

        <label className="prod-field">
          <span>Notes</span>
          <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Optional notes…" />
        </label>
      </form>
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
      });
      if (res.success) {
        toast.success('BOM rule added');
        setRawSku('');
        setQtyPerUnit('');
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
              <span>Qty / Unit</span>
              <input type="number" min="0" step="0.01" value={qtyPerUnit}
                onChange={(e) => setQtyPerUnit(e.target.value)} placeholder="e.g. 4" />
            </label>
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
                        <td style={{ textAlign: 'right' }}>{it.quantity_per_unit}</td>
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
