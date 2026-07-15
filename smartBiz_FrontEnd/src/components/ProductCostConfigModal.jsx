import { useState, useEffect, useMemo } from 'react';
import toast from 'react-hot-toast';
import Modal from '@/components/UI/Modal';
import { getCostConfig, getBomItems, upsertCostConfig } from '@/services/api';

/**
 * ProductCostConfigModal — set the per-unit cost components + pricing for a product.
 * Live preview recomputes on every keystroke. Direct-material cost is estimated from
 * the product's BOM (the authoritative value is computed server-side at batch FINISHED).
 *
 * Props: { productSku, productName, onSave(config), onClose() }
 */

const fmt = (n) => `Rs. ${Number(n || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
const num = (v) => (v === '' || v == null ? 0 : Number(v) || 0);

const lbl = { fontSize: 12, color: '#888780', fontWeight: 500, display: 'block', marginBottom: 4 };
const inp = {
  background: '#0D0D1A', border: '1px solid rgba(255,255,255,0.12)', borderRadius: 8,
  color: '#e0dff5', fontSize: 14, height: 38, padding: '0 12px', width: '100%', outline: 'none',
};
const field = { marginBottom: 12 };

export default function ProductCostConfigModal({ productSku, productName, onSave, onClose }) {
  const [form, setForm] = useState({
    direct_labor_per_unit: '', moh_per_unit: '', sga_per_unit: '',
    logistics_per_unit: '', target_margin_pct: '30', fixed_selling_price: '',
  });
  const [dmCost, setDmCost] = useState(0);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);

  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  useEffect(() => {
    let alive = true;
    (async () => {
      const [cfgRes, bomRes] = await Promise.all([getCostConfig(productSku), getBomItems()]);
      if (!alive) return;
      if (cfgRes.success && cfgRes.data) {
        const c = cfgRes.data;
        setForm({
          direct_labor_per_unit: c.direct_labor_per_unit ?? '',
          moh_per_unit: c.moh_per_unit ?? '',
          sga_per_unit: c.sga_per_unit ?? '',
          logistics_per_unit: c.logistics_per_unit ?? '',
          target_margin_pct: c.target_margin_pct ?? '30',
          fixed_selling_price: c.fixed_selling_price ?? '',
        });
      }
      if (bomRes.success && bomRes.data) {
        const group = bomRes.data[productSku];
        setDmCost(Number(group?.total_cost_per_unit || 0));
      }
      setLoading(false);
    })();
    return () => { alive = false; };
  }, [productSku]);

  const preview = useMemo(() => {
    const dl = num(form.direct_labor_per_unit), moh = num(form.moh_per_unit);
    const sga = num(form.sga_per_unit), log = num(form.logistics_per_unit);
    const total = Math.round((dmCost + dl + moh + sga + log) * 100) / 100;
    const margin = num(form.target_margin_pct);
    const fixed = num(form.fixed_selling_price);
    const price = fixed > 0 ? fixed : Math.round(total * (1 + margin / 100) * 100) / 100;
    const profit = Math.round((price - total) * 100) / 100;
    const realMargin = price > 0 ? ((price - total) / price) * 100 : 0;
    return { dl, moh, sga, log, total, margin, price, profit, realMargin };
  }, [form, dmCost]);

  const save = async () => {
    setBusy(true);
    try {
      const payload = {
        product_sku: productSku,
        product_name: productName || productSku,
        direct_labor_per_unit: num(form.direct_labor_per_unit),
        moh_per_unit: num(form.moh_per_unit),
        sga_per_unit: num(form.sga_per_unit),
        logistics_per_unit: num(form.logistics_per_unit),
        target_margin_pct: num(form.target_margin_pct),
        fixed_selling_price: form.fixed_selling_price === '' ? null : num(form.fixed_selling_price),
      };
      const res = await upsertCostConfig(payload);
      if (res.success) {
        toast.success('Cost config saved');
        onSave?.(res.data);
      } else {
        toast.error(res.error || 'Failed to save cost config');
      }
    } catch {
      toast.error('Network error while saving cost config');
    } finally {
      setBusy(false);
    }
  };

  const footer = (
    <>
      <button className="prod-btn prod-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="prod-btn prod-btn-primary" onClick={save} disabled={busy || loading}>
        {busy ? 'Saving…' : 'Save Cost Config'}
      </button>
    </>
  );

  const money = (k, label) => (
    <label style={field}>
      <span style={lbl}>{label}</span>
      <input type="number" min="0" step="0.01" style={inp} value={form[k]} onChange={set(k)} placeholder="0" />
    </label>
  );

  const previewRow = (label, value, opts = {}) => (
    <div style={{ display: 'flex', justifyContent: 'space-between', padding: '3px 0', ...opts.style }}>
      <span style={{ color: opts.strong ? '#e0dff5' : '#888780', fontWeight: opts.strong ? 700 : 400 }}>{label}</span>
      <span style={{ fontWeight: opts.strong ? 700 : 500, color: opts.color || '#e0dff5' }}>{value}</span>
    </div>
  );

  return (
    <Modal isOpen onClose={onClose} title={`Set Production Cost Config — ${productName || productSku}`} footer={footer} size="lg">
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <div>
          <div style={{ ...lbl, fontSize: 13, marginBottom: 8, color: '#AFA9EC' }}>Cost Components (per unit, Rs.)</div>
          {money('direct_labor_per_unit', 'Direct Labor (DL)')}
          {money('moh_per_unit', 'Manufacturing Overhead (MOH)')}
          {money('sga_per_unit', 'SG&A')}
          {money('logistics_per_unit', 'Logistics & Fulfillment')}
        </div>
        <div>
          <div style={{ ...lbl, fontSize: 13, marginBottom: 8, color: '#AFA9EC' }}>Pricing</div>
          <label style={field}>
            <span style={lbl}>Target Profit Margin (%)</span>
            <input type="number" min="0" step="0.1" style={inp} value={form.target_margin_pct} onChange={set('target_margin_pct')} placeholder="30" />
          </label>
          <label style={field}>
            <span style={lbl}>Fixed Selling Price (optional, Rs.)</span>
            <input type="number" min="0" step="0.01" style={inp} value={form.fixed_selling_price} onChange={set('fixed_selling_price')} placeholder="overrides margin formula" />
          </label>
        </div>
      </div>

      <div style={{ marginTop: 8, background: '#0D0D1A', border: '1px solid rgba(175,169,236,0.25)', borderRadius: 10, padding: '12px 14px' }}>
        <div style={{ color: '#888780', fontSize: 12, marginBottom: 6 }}>Based on your inputs and BOM material costs:</div>
        {previewRow('Direct Materials (from BOM)', fmt(dmCost))}
        {previewRow('Direct Labor', fmt(preview.dl))}
        {previewRow('MOH', fmt(preview.moh))}
        {previewRow('SG&A', fmt(preview.sga))}
        {previewRow('Logistics', fmt(preview.log))}
        {previewRow('Total Cost / unit', fmt(preview.total), { strong: true, style: { borderTop: '1px solid rgba(255,255,255,0.12)', marginTop: 4, paddingTop: 6 } })}
        {previewRow('Target Margin', `${preview.margin}%`)}
        {previewRow('Suggested Price', fmt(preview.price), { strong: true, color: '#AFA9EC' })}
        {previewRow('Est. Profit / unit', fmt(preview.profit), { color: preview.profit >= 0 ? '#4ade80' : '#f87171' })}
      </div>
    </Modal>
  );
}
