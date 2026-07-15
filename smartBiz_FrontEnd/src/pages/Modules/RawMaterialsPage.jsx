/**
 * RawMaterialsPage.jsx
 * Raw-material inventory — a genuinely separate resource from finished-goods
 * Inventory (its own `raw_materials` table + API), so it gets its own page with
 * the supplier / lead_time_days / material_grade columns finished goods don't have.
 */

import { useState, useEffect, useCallback, useMemo } from 'react';
import toast from 'react-hot-toast';
import {
  HiOutlineBeaker,
  HiOutlineArrowPath,
  HiOutlinePlus,
  HiOutlineMagnifyingGlass,
} from 'react-icons/hi2';
import { fetchRawMaterials, createRawMaterial } from '@/services/api';
import Modal from '@/components/UI/Modal';
import Badge from '@/components/UI/Badge';
import UnitSelect from '@/components/UnitSelect';
import './ProductionPage.css';
import './RawMaterialsPage.css';

function fmtMoney(n) {
  const v = Number(n);
  return Number.isFinite(v) ? `PKR ${v.toFixed(2)}` : '—';
}

function fmtDate(d) {
  if (!d) return '—';
  return new Date(String(d).slice(0, 10) + 'T00:00:00').toLocaleDateString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric',
  });
}

export default function RawMaterialsPage() {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [showCreate, setShowCreate] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchRawMaterials();
      if (res.success) setRows(Array.isArray(res.data) ? res.data : []);
      else toast.error(res.error || 'Failed to load raw materials');
    } catch {
      toast.error('Network error while loading raw materials');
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

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) =>
      (r.item_name || '').toLowerCase().includes(q) ||
      (r.sku || '').toLowerCase().includes(q) ||
      (r.supplier || '').toLowerCase().includes(q)
    );
  }, [rows, search]);

  return (
    <div className="production-page fade-in">
      {/* Header */}
      <div className="production-header">
        <div>
          <h1 className="production-title">
            <HiOutlineBeaker className="production-title-icon" />
            Raw Materials
          </h1>
          <p className="production-subtitle">Production inputs — consumed by the Production module, never sold directly</p>
        </div>
        <div className="production-header-actions">
          <button className="prod-btn prod-btn-ghost" onClick={refresh} title="Refresh">
            <HiOutlineArrowPath /> Refresh
          </button>
          <button className="prod-btn prod-btn-primary" onClick={() => setShowCreate(true)}>
            <HiOutlinePlus /> Add Raw Material
          </button>
        </div>
      </div>

      {/* Search */}
      <div className="prod-controls">
        <div />
        <div className="prod-search">
          <HiOutlineMagnifyingGlass className="prod-search-icon" />
          <input
            type="text"
            placeholder="Search name, SKU, supplier…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
      </div>

      {/* Table */}
      <div className="prod-table-card card-static">
        {loading ? (
          <div className="prod-state">
            <HiOutlineArrowPath className="spin" style={{ width: 24, height: 24 }} />
            <span>Loading raw materials…</span>
          </div>
        ) : filtered.length === 0 ? (
          <div className="prod-state">
            <span className="prod-empty-icon">🧪</span>
            <p>No raw materials yet.</p>
            <p className="prod-empty-sub">Add one with “Add Raw Material”, or via chat (“add a raw material called Steel Sheet”).</p>
          </div>
        ) : (
          <div className="prod-table-wrap">
            <table className="prod-table">
              <thead>
                <tr>
                  <th style={{ width: 60 }}>#</th>
                  <th>Material</th>
                  <th>SKU</th>
                  <th style={{ textAlign: 'right' }}>Qty</th>
                  <th style={{ textAlign: 'right' }}>Unit Cost</th>
                  <th>Supplier</th>
                  <th style={{ textAlign: 'right' }}>Lead Time</th>
                  <th>Grade</th>
                  <th>Expiry</th>
                  <th style={{ textAlign: 'center' }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((r) => {
                  const low = r.reorder_level != null && r.quantity <= r.reorder_level;
                  return (
                    <tr key={r.item_id}>
                      <td className="prod-cell-id">{r.item_id}</td>
                      <td><span className="prod-product-name">{r.item_name}</span></td>
                      <td><span className="prod-product-sku">{r.sku}</span></td>
                      <td style={{ textAlign: 'right', fontWeight: 600, color: low ? '#f87171' : undefined }}>
                        {r.quantity}
                        <span className="prod-muted" style={{ fontSize: '0.78rem', marginLeft: 4 }}>{r.unit_of_measure || 'pcs'}</span>
                        {low ? ' ⚠' : ''}
                      </td>
                      <td style={{ textAlign: 'right' }}>{fmtMoney(r.unit_cost)}</td>
                      <td>{r.supplier || <span className="prod-muted">—</span>}</td>
                      <td style={{ textAlign: 'right' }}>
                        {r.lead_time_days != null ? `${r.lead_time_days}d` : <span className="prod-muted">—</span>}
                      </td>
                      <td>{r.material_grade || <span className="prod-muted">—</span>}</td>
                      <td>{fmtDate(r.expiry_date)}</td>
                      <td style={{ textAlign: 'center' }}>
                        {low
                          ? <Badge variant="red" dot>Low Stock</Badge>
                          : <Badge variant="green" dot>In Stock</Badge>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {showCreate && (
        <CreateRawMaterialModal
          onClose={() => setShowCreate(false)}
          onCreated={() => { setShowCreate(false); refresh(); }}
        />
      )}
    </div>
  );
}

function CreateRawMaterialModal({ onClose, onCreated }) {
  const [form, setForm] = useState({
    item_name: '', sku: '', quantity: 0, unit_of_measure: 'pcs', unit_cost: 0, reorder_level: 10,
    supplier: '', lead_time_days: '', material_grade: '', expiry_date: '',
  });
  const [busy, setBusy] = useState(false);

  const set = (k, v) => setForm((p) => ({ ...p, [k]: v }));

  const submit = async (e) => {
    e.preventDefault();
    if (!form.item_name.trim()) { toast.error('Material name is required'); return; }
    setBusy(true);
    try {
      // Strip empty optionals so the backend stores null rather than "".
      const data = {
        item_name: form.item_name.trim(),
        quantity: Number(form.quantity) || 0,
        unit_of_measure: form.unit_of_measure || 'pcs',
        unit_cost: Number(form.unit_cost) || 0,
        reorder_level: Number(form.reorder_level) || 10,
      };
      if (form.sku.trim()) data.sku = form.sku.trim();
      if (form.supplier.trim()) data.supplier = form.supplier.trim();
      if (form.lead_time_days !== '') data.lead_time_days = Number(form.lead_time_days);
      if (form.material_grade.trim()) data.material_grade = form.material_grade.trim();
      if (form.expiry_date) data.expiry_date = form.expiry_date;

      const res = await createRawMaterial(data);
      if (res.success && res.data?.ok) {
        toast.success(res.data.message || 'Raw material added');
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
        onCreated();
      } else {
        toast.error(res.data?.message || res.error || 'Failed to add raw material');
      }
    } catch {
      toast.error('Network error while adding raw material');
    } finally {
      setBusy(false);
    }
  };

  const footer = (
    <>
      <button className="prod-btn prod-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="prod-btn prod-btn-primary" onClick={submit} disabled={busy} form="create-rm-form">
        {busy ? <HiOutlineArrowPath className="spin" /> : <HiOutlinePlus />} Add Raw Material
      </button>
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title="New Raw Material" footer={footer} size="md">
      <form id="create-rm-form" className="prod-form" onSubmit={submit}>
        <label className="prod-field">
          <span>Material Name *</span>
          <input value={form.item_name} onChange={(e) => set('item_name', e.target.value)} placeholder="e.g. Steel Sheet" required />
        </label>

        <div className="prod-field-row">
          <label className="prod-field">
            <span>SKU (auto if blank)</span>
            <input value={form.sku} onChange={(e) => set('sku', e.target.value)} placeholder="RM-…" />
          </label>
          <label className="prod-field">
            <span>Quantity</span>
            <input type="number" min="0" value={form.quantity} onChange={(e) => set('quantity', e.target.value)} />
          </label>
          <div className="prod-field">
            <UnitSelect value={form.unit_of_measure} onChange={(u) => set('unit_of_measure', u)} label="Unit" />
          </div>
        </div>

        <div className="prod-field-row">
          <label className="prod-field">
            <span>Unit Cost (PKR)</span>
            <input type="number" min="0" step="0.01" value={form.unit_cost} onChange={(e) => set('unit_cost', e.target.value)} />
          </label>
          <label className="prod-field">
            <span>Reorder Level</span>
            <input type="number" min="0" value={form.reorder_level} onChange={(e) => set('reorder_level', e.target.value)} />
          </label>
        </div>

        <div className="prod-field-row">
          <label className="prod-field">
            <span>Supplier</span>
            <input value={form.supplier} onChange={(e) => set('supplier', e.target.value)} placeholder="Optional" />
          </label>
          <label className="prod-field">
            <span>Lead Time (days)</span>
            <input type="number" min="0" value={form.lead_time_days} onChange={(e) => set('lead_time_days', e.target.value)} placeholder="Optional" />
          </label>
        </div>

        <div className="prod-field-row">
          <label className="prod-field">
            <span>Material Grade</span>
            <input value={form.material_grade} onChange={(e) => set('material_grade', e.target.value)} placeholder="Optional" />
          </label>
          <label className="prod-field">
            <span>Expiry Date</span>
            <input type="date" value={form.expiry_date} onChange={(e) => set('expiry_date', e.target.value)} />
          </label>
        </div>
      </form>
    </Modal>
  );
}
