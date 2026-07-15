import { useState, useEffect } from 'react';
import { Bot, Info, BarChart2, PenLine, SquarePen, ThumbsDown } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import Badge from '@/components/UI/Badge';
import Button from '@/components/UI/Button';
import UnitSelect from '@/components/UnitSelect';
import { HiOutlineCheck, HiOutlineXMark } from 'react-icons/hi2';
import { authHeaders } from '@/services/api';
import useChatStore from '@/stores/chatStore';
import './ChatMessage.css';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

function formatTime(ts) {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ─── Inline helper: single field input ───────────────────────────────────────
function FieldInput({ fieldKey, value, onChange }) {
  const isDateField = fieldKey.toLowerCase().includes('date');
  const isBoolField = typeof value === 'boolean' || fieldKey === 'is_active' || fieldKey === 'is_paid_leave';
  const isLeaveStatus = fieldKey === 'leave_status';
  const isNumberField = !isDateField && !isBoolField && !isLeaveStatus && typeof value === 'number';

  // Boolean toggle
  if (isBoolField) {
    const checked = value === true || value === 'true';
    return (
      <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer', userSelect: 'none' }}>
        <div
          onClick={() => onChange(!checked)}
          style={{
            width: '44px', height: '24px', borderRadius: '12px',
            background: checked ? '#3b82f6' : 'rgba(255,255,255,0.1)',
            position: 'relative', cursor: 'pointer', transition: 'background 0.2s',
            flexShrink: 0,
          }}
        >
          <div style={{
            position: 'absolute', top: '3px',
            left: checked ? '23px' : '3px',
            width: '18px', height: '18px', borderRadius: '50%',
            background: '#fff', transition: 'left 0.2s',
            boxShadow: '0 1px 3px rgba(0,0,0,0.3)',
          }} />
        </div>
        <span style={{ fontSize: '0.88rem', color: checked ? '#60a5fa' : 'rgba(255,255,255,0.4)', fontWeight: 600 }}>
          {checked ? 'Yes' : 'No'}
        </span>
      </label>
    );
  }

  // Leave status dropdown
  if (isLeaveStatus) {
    return (
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        style={{ width: '100%', padding: '8px 12px', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px', fontSize: '0.9rem', background: '#0f172a', color: '#f1f5f9', outline: 'none', colorScheme: 'dark' }}
      >
        <option value="">— Select Status —</option>
        <option value="Active">Active</option>
        <option value="On Leave (Paid)">On Leave (Paid)</option>
        <option value="On Leave (Unpaid)">On Leave (Unpaid)</option>
        <option value="Suspended">Suspended</option>
      </select>
    );
  }

  const safeVal =
    value === null || value === undefined
      ? ''
      : typeof value === 'object'
        ? JSON.stringify(value)
        : value;

  const displayVal = isDateField ? String(safeVal).slice(0, 10) : String(safeVal);

  return (
    <input
      type={isDateField ? 'date' : isNumberField ? 'number' : 'text'}
      value={displayVal}
      placeholder={isDateField ? 'YYYY-MM-DD' : ''}
      onChange={(e) =>
        onChange(isNumberField ? parseFloat(e.target.value) : e.target.value)
      }
      style={{
        width: '100%',
        padding: '7px 10px',
        border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: '6px',
        fontSize: '0.9rem',
        color: '#f1f5f9',
        background: '#1a2235',
        colorScheme: 'dark',
        outline: 'none',
      }}
    />
  );
}

// ─── OCR batch mode: array of items + transaction toggle ─────────────────────
function BatchReceiptForm({ payload, onConfirm, onDiscard }) {
  const [txType, setTxType] = useState(payload.transaction_type || 'add');
  const [items, setItems] = useState(
    () => (Array.isArray(payload.data) ? payload.data : []).map((item) => ({ ...item }))
  );

  const updateItem = (idx, key, val) => {
    setItems((prev) => {
      const next = [...prev];
      next[idx] = { ...next[idx], [key]: val };
      return next;
    });
  };

  const handleConfirm = () => {
    onConfirm({
      ...payload,
      transaction_type: txType,
      data: items,
      _ui_message: undefined,
    });
  };

  return (
    <div className="chat-action-card">
      <div className="chat-action-header">
        <Badge variant="amber">Receipt Items</Badge>
        <span className="chat-action-table">
          {items.length} item{items.length !== 1 ? 's' : ''} extracted
        </span>
      </div>

      {/* Transaction type toggle */}
      <div style={{ marginBottom: '16px' }}>
        <label style={darkLabel}>Transaction Type</label>
        <select
          value={txType}
          onChange={(e) => setTxType(e.target.value)}
          style={{ width: '100%', padding: '10px 14px', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px', fontSize: '0.92rem', fontWeight: 600, background: '#0f172a', color: txType === 'add' ? '#34d399' : '#f87171', cursor: 'pointer', outline: 'none', colorScheme: 'dark' }}
        >
          <option value="add">+ Add Items to Inventory (Purchase / Inbound)</option>
          <option value="deduct">- Remove Items from Inventory (Sale / Outbound)</option>
        </select>
      </div>

      {/* Per-item fields */}
      {items.map((item, idx) => (
        <div
          key={idx}
          style={{
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '10px',
            padding: '14px 16px',
            marginBottom: '12px',
          }}
        >
          <div style={{ fontWeight: 700, fontSize: '0.85rem', color: '#93c5fd', marginBottom: '12px', letterSpacing: '0.02em' }}>
            {idx + 1}. {item.item_name || '(unnamed item)'}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
            {/* item_name */}
            <div style={{ gridColumn: '1 / -1' }}>
              <label style={labelStyle}>Item Name</label>
              <FieldInput fieldKey="item_name" value={item.item_name} onChange={(v) => updateItem(idx, 'item_name', v)} />
            </div>

            {/* quantity */}
            <div>
              <label style={labelStyle}>Quantity</label>
              <FieldInput fieldKey="quantity" value={item.quantity} onChange={(v) => updateItem(idx, 'quantity', v)} />
            </div>

            {/* unit_cost */}
            <div>
              <label style={labelStyle}>Unit Cost</label>
              <FieldInput fieldKey="unit_cost" value={item.unit_cost} onChange={(v) => updateItem(idx, 'unit_cost', v)} />
            </div>

            {/* batch_number — only relevant for inbound */}
            {txType === 'add' && (
              <div>
                <label style={labelStyle}>Batch Number</label>
                <FieldInput fieldKey="batch_number" value={item.batch_number ?? ''} onChange={(v) => updateItem(idx, 'batch_number', v || null)} />
              </div>
            )}

            {/* expiry_date — only relevant for inbound */}
            {txType === 'add' && (
              <div>
                <label style={labelStyle}>Expiry Date</label>
                <FieldInput fieldKey="expiry_date" value={item.expiry_date ?? ''} onChange={(v) => updateItem(idx, 'expiry_date', v || null)} />
              </div>
            )}
          </div>

          {/* Live line total — reacts to quantity / unit_cost changes */}
          <div style={{
            marginTop: '10px',
            padding: '8px 12px',
            background: 'rgba(59,130,246,0.08)',
            border: '1px solid rgba(59,130,246,0.15)',
            borderRadius: '8px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            fontSize: '0.85rem',
          }}>
            <span style={{ color: 'rgba(255,255,255,0.5)', fontWeight: 500 }}>
              Line Total ({parseFloat(item.quantity || 0)} × {parseFloat(item.unit_cost || 0).toFixed(2)})
            </span>
            <span style={{ color: '#60a5fa', fontWeight: 700, fontSize: '0.95rem' }}>
              ${(parseFloat(item.quantity || 0) * parseFloat(item.unit_cost || 0)).toFixed(2)}
            </span>
          </div>
        </div>
      ))}

      {/* Receipt Grand Total — sum of all line totals */}
      {items.length > 0 && (
        <div style={{
          background: 'rgba(16,185,129,0.08)',
          border: '1px solid rgba(16,185,129,0.2)',
          borderRadius: '10px',
          padding: '14px 16px',
          marginBottom: '14px',
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px', fontSize: '0.82rem', color: 'rgba(255,255,255,0.5)' }}>
            <span>{items.length} item{items.length !== 1 ? 's' : ''}</span>
            <span>Qty × Unit Cost</span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700, fontSize: '1.05rem', borderTop: '1px solid rgba(16,185,129,0.2)', paddingTop: '10px' }}>
            <span style={{ color: '#f1f5f9' }}>Receipt Total</span>
            <span style={{ color: '#34d399', fontSize: '1.15rem' }}>
              ${items.reduce((sum, it) => sum + (parseFloat(it.quantity || 0) * parseFloat(it.unit_cost || 0)), 0).toFixed(2)}
            </span>
          </div>
        </div>
      )}

      <div className="chat-action-buttons">
        <Button variant="success" size="sm" icon={HiOutlineCheck} onClick={handleConfirm}>
          Confirm
        </Button>
        <Button variant="danger" size="sm" icon={HiOutlineXMark} onClick={onDiscard}>
          Discard
        </Button>
      </div>
    </div>
  );
}

const labelStyle = {
  display: 'block',
  fontWeight: 600,
  marginBottom: '4px',
  fontSize: '0.72rem',
  color: 'rgba(255,255,255,0.5)',
  textTransform: 'uppercase',
  letterSpacing: '0.05em',
};

const darkLabel = {
  display: 'block',
  fontWeight: 600,
  marginBottom: '6px',
  fontSize: '0.72rem',
  color: 'rgba(255,255,255,0.5)',
  textTransform: 'uppercase',
  letterSpacing: '0.05em',
};

// ─── Standard single-item HITL form (chat-based modifications) ───────────────
function SingleItemForm({ payload, onConfirm, onDiscard, onClose }) {
  const isSale = payload?.target_table === 'sale_records';
  // Profit preview from the backend (app.py attaches it onto the payload for sales).
  const salePreview = payload?.sale_preview || null;

  const [formData, setFormData] = useState(() => {
    const raw = payload?.new_data || payload?.data || {};
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
    return Object.fromEntries(Object.entries(raw).filter(([k]) => !k.startsWith('_')));
  });

  const [customers, setCustomers] = useState([]);
  const [customerId, setCustomerId] = useState(payload?.data?.customer_id ?? '');
  const [taxRate, setTaxRate] = useState(payload?.data?.tax_rate ?? 0);
  const [discountPct, setDiscountPct] = useState(payload?.data?.discount_applied ?? 0);
  const [pdfUrl, setPdfUrl] = useState(null);

  // Fetch customer list only for sales
  useEffect(() => {
    if (!isSale) return;
    fetch(`${API_BASE}/api/customers`, { headers: authHeaders() })
      .then((r) => r.json())
      .then((res) => {
        // GET /api/customers is wrapped as { ok, data: [...] }; tolerate a raw array too.
        const list = Array.isArray(res) ? res : (Array.isArray(res?.data) ? res.data : []);
        setCustomers(list);
      })
      .catch((err) => console.warn('[SingleItemForm] customers fetch failed:', err));
  }, [isSale]);

  // Reactive totals — recalculate whenever any pricing input changes
  const [totals, setTotals] = useState({ subtotal: 0, discountAmt: 0, taxAmt: 0, grandTotal: 0 });
  useEffect(() => {
    const qty = parseFloat(formData?.quantity_sold ?? formData?.quantity ?? 0);
    const price = parseFloat(formData?.unit_price ?? formData?.unit_cost ?? 0);
    const sub = Math.round(qty * price * 100) / 100;
    const disc = Math.round(sub * (parseFloat(discountPct) / 100) * 100) / 100;
    const taxable = sub - disc;
    const tax = Math.round(taxable * (parseFloat(taxRate) / 100) * 100) / 100;
    setTotals({ subtotal: sub, discountAmt: disc, taxAmt: tax, grandTotal: taxable + tax });
  }, [formData, discountPct, taxRate]);
  const { subtotal, discountAmt, taxAmt, grandTotal } = totals;

  const handleConfirm = async () => {
    if (isSale) {
      // Fields that are UI-display-only and must never be sent to the backend
      const UI_ONLY = new Set([
        'unit_price', 'item_id', 'current_stock', 'stock_after_sale',
        'subtotal', 'grand_total', 'discountAmt', 'taxAmt',
      ]);
      // Strip UI-only keys; coerce any currency strings ("$1,234.50") to numbers
      const sanitized = Object.fromEntries(
        Object.entries(formData)
          .filter(([k]) => !UI_ONLY.has(k))
          .map(([k, v]) => {
            if (typeof v === 'string') {
              const stripped = v.replace(/[$,]/g, '').trim();
              const num = parseFloat(stripped);
              if (stripped !== '' && !isNaN(num)) return [k, num];
            }
            return [k, v];
          })
      );
      const enriched = {
        ...payload,
        data: {
          ...sanitized,
          customer_id: customerId || null,
          tax_rate: parseFloat(taxRate) || 0,
          discount_applied: parseFloat(discountPct) || 0,
          sale_price: totals.grandTotal,  // always a clean float, never a formatted string
        },
      };
      try {
        const res = await fetch(`${API_BASE}/api/execute-action`, {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ payload: enriched }),
        });
        if (!res.ok) {
          const errText = await res.text();
          throw new Error(`Server error ${res.status}: ${errText.slice(0, 200)}`);
        }
        const result = await res.json();
        if (result.success && result.data?.ok) {
          window.dispatchEvent(new CustomEvent('databaseUpdated'));
          if (result.data?.pdf_url) {
            setPdfUrl(result.data.pdf_url);
          } else {
            onClose?.();
          }
        } else {
          alert(`Sale failed: ${result.data?.message ?? result.error ?? 'Unknown error'}`);
        }
      } catch (err) {
        console.error('[SingleItemForm] sale confirm error:', err);
        alert(`Network error — ${err.message}`);
      }
    } else {
      // Sanitize boolean fields before sending to backend
      const BOOL_FIELDS = new Set(['is_active', 'is_paid_leave']);
      const sanitizedFormData = Object.fromEntries(
        Object.entries(formData).map(([k, v]) => {
          if (BOOL_FIELDS.has(k)) return [k, v === true || v === 'true'];
          return [k, v];
        })
      );
      const enriched = {
        ...payload,
        ...(payload.new_data !== undefined ? { new_data: sanitizedFormData } : { data: sanitizedFormData }),
      };
      delete enriched._ui_message;
      onConfirm(enriched);
    }
  };

  const conditions = payload?.conditions || payload?.identifier || null;

  return (
    <div className="chat-action-card">
      <div className="chat-action-header">
        <Badge variant="amber">Pending Action</Badge>
        <span className="chat-action-table">
          {payload?.action} on {payload?.target_table}
        </span>
      </div>

      {/* _ui_message banner */}
      {(payload?._ui_message || payload?.data?._ui_message) && (
        <div className="ui-alert-banner flex items-center gap-2">
          <Info className="w-4 h-4 shrink-0" />
          {payload?._ui_message || payload?.data?._ui_message}
        </div>
      )}

      {/* Read-only conditions (WHERE clause for UPDATE) */}
      {conditions && Object.keys(conditions).length > 0 && (
        <div style={{ marginBottom: '14px', padding: '12px 14px', background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)', borderRadius: '10px' }}>
          <label style={{ display: 'block', fontWeight: 700, marginBottom: '8px', fontSize: '0.7rem', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
            Matching Record
          </label>
          {Object.entries(conditions).map(([key, val]) => (
            <div key={key} style={{ marginBottom: '8px' }}>
              <label style={{ display: 'block', fontWeight: 600, marginBottom: '3px', textTransform: 'capitalize', fontSize: '0.78rem', color: 'rgba(255,255,255,0.4)' }}>
                {key.replace(/_/g, ' ')}
              </label>
              <input
                type="text"
                value={val ?? ''}
                disabled
                style={{ width: '100%', padding: '8px 12px', border: '1px solid rgba(255,255,255,0.06)', borderRadius: '8px', fontSize: '0.88rem', background: 'rgba(255,255,255,0.03)', color: 'rgba(255,255,255,0.3)', boxSizing: 'border-box' }}
              />
            </div>
          ))}
        </div>
      )}

      {/* Dynamic fields */}
      <div className="hitl-modal-body">
        {Object.keys(formData || {}).map((key) => {
          if (isSale && (key === 'discount_applied' || key === 'tax_rate')) return null;
          // Hide sale_price for sales — it's computed as Grand Total from qty × unit_price
          if (isSale && key === 'sale_price') return null;
          const rawVal = formData[key];
          // Render the unit field as a proper grouped dropdown (validated on confirm).
          if (key === 'unit_of_measure') {
            return (
              <div key={key} style={{ marginBottom: '12px' }}>
                <UnitSelect
                  value={rawVal || 'pcs'}
                  onChange={(v) => setFormData((prev) => ({ ...prev, [key]: v }))}
                  label="Unit of measure"
                />
              </div>
            );
          }
          return (
            <div key={key} style={{ marginBottom: '12px' }}>
              <label style={{ display: 'block', fontWeight: 600, marginBottom: '4px', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'rgba(255,255,255,0.5)' }}>
                {key.replace(/_/g, ' ')}
              </label>
              <FieldInput fieldKey={key} value={rawVal} onChange={(v) => setFormData((prev) => ({ ...prev, [key]: v }))} />
            </div>
          );
        })}
      </div>

      {/* ── Sales-only: Customer, Tax, Discount, Live Total ───────────── */}
      {isSale && (
        <>
          {/* CRM Customer Dropdown */}
          <div style={{ marginBottom: '14px' }}>
            <label style={saleFieldLabel}>Customer</label>
            <select
              value={customerId}
              onChange={(e) => setCustomerId(e.target.value)}
              style={saleSelectStyle}
            >
              <option value="">— Walk-in / No Customer —</option>
              {customers.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.full_name ?? ''}{c.company_name ? ` (${c.company_name})` : ''}
                </option>
              ))}
            </select>            {!customerId && payload?.data?.customer_name && (
              <p style={{ margin: '4px 0 0', fontSize: '0.8rem', color: '#ffffff' }}>
                Suggested: <strong>{payload.data.customer_name}</strong>
              </p>
            )}          </div>

          {/* Discount & Tax */}
          <div style={{ display: 'flex', gap: '12px', marginBottom: '14px' }}>
            <div style={{ flex: 1 }}>
              <label style={saleFieldLabel}>Discount (%)</label>
              <input
                type="number" min="0" max="100" step="0.1"
                value={discountPct}
                onChange={(e) => setDiscountPct(e.target.value)}
                style={saleInputStyle}
              />
            </div>
            <div style={{ flex: 1 }}>
              <label style={saleFieldLabel}>Tax Rate (%)</label>
              <input
                type="number" min="0" max="100" step="0.1"
                value={taxRate}
                onChange={(e) => setTaxRate(e.target.value)}
                style={saleInputStyle}
              />
            </div>
          </div>

          {/* Live Grand Total Summary */}
          <div style={{ background: 'rgba(59,130,246,0.08)', border: '1px solid rgba(59,130,246,0.2)', borderRadius: '10px', padding: '14px 16px', marginBottom: '16px', fontSize: '0.88rem', color: '#e2e8f0' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px', color: 'rgba(255,255,255,0.6)' }}>
              <span>Subtotal</span><span>${subtotal.toFixed(2)}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px', color: '#fbbf24' }}>
              <span>Discount ({discountPct}%)</span><span>-${discountAmt.toFixed(2)}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '10px', color: 'rgba(255,255,255,0.5)' }}>
              <span>Tax ({taxRate}%)</span><span>+${taxAmt.toFixed(2)}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700, fontSize: '1rem', borderTop: '1px solid rgba(59,130,246,0.25)', paddingTop: '10px' }}>
              <span style={{ color: '#f1f5f9' }}>Grand Total</span>
              <span style={{ color: '#60a5fa', fontSize: '1.1rem' }}>${grandTotal.toFixed(2)}</span>
            </div>
          </div>

          {/* Profit Summary card — cost vs selling price + gross profit */}
          {salePreview && (
            <div style={{
              background: 'rgba(13,13,26,0.6)',
              border: `1px solid ${salePreview.selling_below_cost ? '#F09595' : '#5DCAA5'}`,
              borderRadius: '10px', padding: '14px 16px', marginBottom: '16px',
            }}>
              <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                <tbody>
                  <tr>
                    <td style={{ color: '#888780', fontSize: '13px', paddingBottom: '6px' }}>Cost Price (COGS)</td>
                    <td style={{ color: '#e0dff5', textAlign: 'right', fontFamily: 'monospace' }}>
                      Rs. {Number(salePreview.cost_price || 0).toFixed(2)} / unit
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: '#888780', fontSize: '13px', paddingBottom: '6px' }}>Selling Price</td>
                    <td style={{ color: '#e0dff5', textAlign: 'right', fontFamily: 'monospace', fontWeight: 600 }}>
                      Rs. {Number(salePreview.unit_price || 0).toFixed(2)} / unit
                    </td>
                  </tr>
                  <tr><td colSpan={2}><div style={{ borderTop: '1px solid rgba(255,255,255,0.08)', margin: '6px 0' }} /></td></tr>
                  <tr>
                    <td style={{ color: '#888780', fontSize: '13px', paddingBottom: '6px' }}>Total Revenue</td>
                    <td style={{ color: '#e0dff5', textAlign: 'right', fontFamily: 'monospace' }}>
                      Rs. {Number(salePreview.grand_total || 0).toFixed(2)}
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: '#888780', fontSize: '13px', paddingBottom: '6px' }}>Total Cost</td>
                    <td style={{ color: '#e0dff5', textAlign: 'right', fontFamily: 'monospace' }}>
                      Rs. {Number(salePreview.total_cost || 0).toFixed(2)}
                    </td>
                  </tr>
                  <tr>
                    <td style={{ fontSize: '14px', fontWeight: 700, color: salePreview.selling_below_cost ? '#F09595' : '#5DCAA5', paddingTop: '6px' }}>
                      {salePreview.selling_below_cost ? '⚠️ Loss' : '💰 Gross Profit'}
                    </td>
                    <td style={{ textAlign: 'right', fontFamily: 'monospace', fontWeight: 700, fontSize: '16px', color: salePreview.selling_below_cost ? '#F09595' : '#5DCAA5', paddingTop: '6px' }}>
                      Rs. {Math.abs(Number(salePreview.profit_amount || 0)).toFixed(2)}
                      <span style={{ fontSize: '12px', marginLeft: '6px', opacity: 0.8 }}>
                        ({salePreview.profit_margin}%)
                      </span>
                    </td>
                  </tr>
                </tbody>
              </table>
              {salePreview.selling_below_cost && (
                <p style={{ color: '#F09595', fontSize: '12px', margin: '10px 0 0', padding: '8px', background: 'rgba(240,149,149,0.08)', borderRadius: '6px' }}>
                  ⚠️ You are selling below your cost price. You will lose
                  Rs. {Math.abs(Number(salePreview.profit_amount || 0)).toFixed(2)} on this sale.
                </p>
              )}
            </div>
          )}
        </>
      )}

      {/* PDF Download (appears only after a successful sale with pdf_url) */}
      {pdfUrl && (
        <div style={{ marginBottom: '14px', padding: '14px 16px', background: 'rgba(16,185,129,0.08)', borderRadius: '10px', border: '1px solid rgba(16,185,129,0.25)' }}>
          <p style={{ margin: '0 0 12px', fontWeight: 600, color: '#34d399', fontSize: '0.9rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
            Sale confirmed! Your invoice is ready.
          </p>
          <a
            href={`${API_BASE}${pdfUrl}`}
            onClick={async (e) => {
              // Protected endpoint — download as an authenticated blob.
              e.preventDefault();
              try {
                const r = await fetch(`${API_BASE}${pdfUrl}`, { headers: authHeaders() });
                if (!r.ok) throw new Error(`Download failed: ${r.status}`);
                const blob = await r.blob();
                const blobUrl = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = blobUrl;
                a.download = pdfUrl.split('/').pop() || 'invoice.pdf';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                window.URL.revokeObjectURL(blobUrl);
              } catch (err) {
                console.error('[ChatMessage] invoice download error:', err);
              }
            }}
            style={{ display: 'inline-block', padding: '9px 20px', background: 'linear-gradient(90deg,#10b981,#059669)', color: '#fff', borderRadius: '8px', fontWeight: 700, textDecoration: 'none', fontSize: '0.88rem' }}
          >
            Download Invoice PDF
          </a>
          <button
            onClick={() => onClose?.()}
            style={{ marginLeft: '10px', padding: '9px 16px', background: 'transparent', border: '1px solid rgba(255,255,255,0.12)', borderRadius: '8px', cursor: 'pointer', color: 'rgba(255,255,255,0.5)', fontWeight: 600, fontSize: '0.88rem' }}
          >
            Close
          </button>
        </div>
      )}

      {/* Action buttons — hidden once PDF is shown */}
      {!pdfUrl && (
        <div className="chat-action-buttons">
          <Button variant="success" size="sm" icon={HiOutlineCheck} onClick={handleConfirm}>
            {isSale ? 'Confirm & Execute' : 'Confirm'}
          </Button>
          <Button variant="danger" size="sm" icon={HiOutlineXMark} onClick={onDiscard}>
            Discard
          </Button>
        </div>
      )}
    </div>
  );
}

// ─── Inline Form action card (renders fields directly in chat) ────────────────
const INLINE_FORM_CONFIG = {
  add_leave: {
    title: 'Submit Leave Request',
    table: 'leave_requests',
    action: 'INSERT',
    fields: [
      { key: 'employee_name', label: 'Employee Name', type: 'text',     required: true },
      { key: 'start_date',    label: 'Start Date',    type: 'date',     required: true },
      { key: 'end_date',      label: 'End Date',      type: 'date',     required: true },
      { key: 'reason',        label: 'Reason',        type: 'textarea' },
      { key: 'is_paid_leave', label: 'Paid Leave',    type: 'boolean',  defaultValue: false },
    ],
  },
  mark_attendance: {
    title: 'Mark Attendance',
    table: 'attendance_logs',
    action: 'INSERT',
    fields: [
      { key: 'employee_name', label: 'Employee Name', type: 'text',   required: true },
      { key: 'date',          label: 'Date',          type: 'date',   required: true },
      { key: 'status',        label: 'Status',        type: 'select', options: ['Present', 'Absent', 'Leave'], required: true, defaultValue: 'Present' },
    ],
  },
  add_inventory: {
    title: 'Add Inventory Item',
    table: 'inventory_items',
    action: 'INSERT',
    fields: [
      { key: 'item_name',     label: 'Item Name',       type: 'text',   required: true },
      { key: 'sku',           label: 'SKU',             type: 'text' },
      { key: 'quantity',      label: 'Quantity',        type: 'number', defaultValue: 0 },
      { key: 'unit_cost',     label: 'Unit Cost ($)',   type: 'number', defaultValue: 0 },
      { key: 'reorder_level', label: 'Reorder Level',  type: 'number', defaultValue: 10 },
      { key: 'batch_number',  label: 'Batch / Lot No.', type: 'text' },
      { key: 'expiry_date',   label: 'Expiry Date',    type: 'date' },
    ],
  },
  add_employee: {
    title: 'Add Employee',
    table: 'hr_employees',
    action: 'INSERT',
    fields: [
      { key: 'full_name',    label: 'Full Name',       type: 'text',    required: true },
      { key: 'department',   label: 'Department',      type: 'text' },
      { key: 'base_salary',  label: 'Base Salary ($)', type: 'number',  defaultValue: 0 },
      { key: 'joining_date', label: 'Joining Date',    type: 'date' },
      { key: 'is_active',    label: 'Active',          type: 'boolean', defaultValue: true },
    ],
  },
  add_finance: {
    title: 'Add Finance Entry',
    table: 'finance_entries',
    action: 'INSERT',
    fields: [
      { key: 'entry_type',       label: 'Type',         type: 'select',  options: ['REVENUE', 'EXPENSE'], required: true },
      { key: 'amount',           label: 'Amount ($)',   type: 'number',  defaultValue: 0 },
      { key: 'expense_category', label: 'Category',    type: 'text' },
      { key: 'description',      label: 'Description', type: 'textarea' },
      { key: 'entry_date',       label: 'Date',         type: 'date' },
    ],
  },
  add_customer: {
    title: 'Add Customer',
    table: 'customers',
    action: 'INSERT',
    fields: [
      { key: 'full_name',    label: 'Full Name',   type: 'text', required: true },
      { key: 'email',        label: 'Email',        type: 'email' },
      { key: 'phone',        label: 'Phone',        type: 'text' },
      { key: 'company_name', label: 'Company',      type: 'text' },
      { key: 'address',      label: 'Address',      type: 'text' },
    ],
  },
};

function InlineFormField({ field, value, onChange }) {
  const inputBase = {
    width: '100%', padding: '8px 12px', borderRadius: '7px',
    border: '1.5px solid rgba(255,255,255,0.12)', fontSize: '0.9rem',
    boxSizing: 'border-box', background: '#1a2235', color: '#ffffff',
    outline: 'none', colorScheme: 'dark',
  };

  if (field.type === 'boolean') {
    const checked = value === true || value === 'true';
    return (
      <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer', userSelect: 'none' }}>
        <div
          onClick={() => onChange(!checked)}
          style={{
            width: '44px', height: '24px', borderRadius: '12px',
            background: checked ? '#3b82f6' : 'rgba(255,255,255,0.1)',
            position: 'relative', transition: 'background 0.2s', flexShrink: 0, cursor: 'pointer',
          }}
        >
          <div style={{
            width: '18px', height: '18px', borderRadius: '50%', background: '#fff',
            position: 'absolute', top: '3px', transition: 'left 0.2s',
            left: checked ? '23px' : '3px',
          }} />
        </div>
        <span style={{ fontSize: '0.88rem', color: checked ? '#60a5fa' : 'rgba(255,255,255,0.4)', fontWeight: 600 }}>
          {checked ? 'Yes' : 'No'}
        </span>
      </label>
    );
  }

  if (field.type === 'select') {
    return (
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        style={{ ...inputBase, appearance: 'auto', colorScheme: 'dark' }}
      >
        <option value="">— Select —</option>
        {(field.options || []).map((opt) => (
          <option key={opt} value={opt}>{opt}</option>
        ))}
      </select>
    );
  }

  if (field.type === 'textarea') {
    return (
      <textarea
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        placeholder={field.placeholder || ''}
        style={{ ...inputBase, resize: 'vertical', minHeight: '72px' }}
      />
    );
  }

  return (
    <input
      type={field.type === 'email' ? 'email' : field.type === 'date' ? 'date' : field.type === 'number' ? 'number' : 'text'}
      value={value ?? ''}
      onChange={(e) => {
        const raw = e.target.value;
        onChange(field.type === 'number' ? (raw === '' ? '' : Number(raw)) : raw);
      }}
      placeholder={field.placeholder || ''}
      required={!!field.required}
      style={inputBase}
    />
  );
}

function InlineFormCard({ form, prefilledData = {} }) {
  const config = INLINE_FORM_CONFIG[form];
  const [submitted, setSubmitted] = useState(false);
  const [successMsg, setSuccessMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);

  const buildInitial = () => {
    if (!config) return {};
    const init = {};
    for (const f of config.fields) {
      const preVal = prefilledData?.[f.key];
      if (preVal !== undefined && preVal !== null && preVal !== '') {
        init[f.key] = preVal;
      } else if (f.defaultValue !== undefined) {
        init[f.key] = f.defaultValue;
      } else {
        init[f.key] = f.type === 'boolean' ? false : '';
      }
    }
    return init;
  };

  const [formData, setFormData] = useState(buildInitial);

  if (!config) {
    return (
      <div className="chat-action-card">
        <span style={{ color: 'rgba(255,255,255,0.5)', fontSize: '0.85rem' }}>Unknown form: {form}</span>
      </div>
    );
  }

  if (submitted) {
    return (
      <div className="chat-action-card" style={{ marginTop: '10px' }}>
        <div style={{ textAlign: 'center', padding: '12px 0' }}>
          <div style={{ fontSize: '1.5rem', marginBottom: '6px' }}>✅</div>
          <div style={{ fontWeight: 700, color: '#34d399', fontSize: '0.95rem', marginBottom: '4px' }}>Saved!</div>
          <div style={{ color: 'rgba(255,255,255,0.55)', fontSize: '0.85rem' }}>{successMsg}</div>
        </div>
      </div>
    );
  }

  const handleSave = async () => {
    for (const f of config.fields) {
      if (f.required && (formData[f.key] === '' || formData[f.key] === null || formData[f.key] === undefined)) {
        setErrorMsg(`"${f.label}" is required.`);
        return;
      }
    }
    setErrorMsg('');
    setIsSubmitting(true);
    try {
      const res = await fetch(`${API_BASE}/api/execute-action`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          payload: {
            action: config.action,
            target_table: config.table,
            data: formData,
          },
        }),
      });
      const result = await res.json();
      if (result.success && result.data?.ok) {
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
        setSuccessMsg(result.data?.message || 'Record saved successfully.');
        setSubmitted(true);
      } else {
        setErrorMsg(result.data?.message ?? result.error ?? 'Save failed. Please try again.');
      }
    } catch (err) {
      setErrorMsg(`Network error — ${err.message}`);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="chat-action-card" style={{ marginTop: '10px' }}>
      <div className="chat-action-header">
        <Badge variant="amber">Pending Action</Badge>
        <span className="chat-action-table">{config.title}</span>
      </div>

      <div className="hitl-modal-body">
        {config.fields.map((field) => (
          <div key={field.key} style={{ marginBottom: '12px' }}>
            <label style={{ display: 'block', fontWeight: 600, marginBottom: '4px', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'rgba(255,255,255,0.5)' }}>
              {field.label}{field.required && <span style={{ color: '#f87171', marginLeft: '3px' }}>*</span>}
            </label>
            <InlineFormField
              field={field}
              value={formData[field.key]}
              onChange={(v) => setFormData((prev) => ({ ...prev, [field.key]: v }))}
            />
          </div>
        ))}
      </div>

      {errorMsg && (
        <div style={{ color: '#f87171', fontSize: '0.85rem', marginBottom: '10px', padding: '8px 12px', background: 'rgba(248,113,113,0.08)', borderRadius: '7px', border: '1px solid rgba(248,113,113,0.2)' }}>
          {errorMsg}
        </div>
      )}

      <div className="chat-action-buttons">
        <Button variant="success" size="sm" icon={HiOutlineCheck} onClick={handleSave} disabled={isSubmitting}>
          {isSubmitting ? 'Saving...' : 'Confirm'}
        </Button>
      </div>
    </div>
  );
}

const saleFieldLabel = {
  display: 'block', fontWeight: 600, marginBottom: '4px',
  fontSize: '0.78rem', textTransform: 'uppercase', color: '#ffffff',
};
const saleInputStyle = {
  width: '100%', padding: '9px 12px', borderRadius: '7px',
  border: '1.5px solid rgba(255,255,255,0.12)', fontSize: '0.95rem', boxSizing: 'border-box',
  background: '#1a2235', color: '#ffffff',
};
const saleSelectStyle = {
  width: '100%', padding: '9px 12px', borderRadius: '7px',
  border: '1.5px solid rgba(255,255,255,0.12)', fontSize: '0.95rem', boxSizing: 'border-box',
  background: '#1a2235', color: '#ffffff',
};

// ─── Generic pending-action card ─────────────────────────────────────────────
// Renders confirm/discard for any response that carries a `pending_action`
// (currently production orders, action_type === "create_production_batch").
// The full preview text is already shown in the message bubble above; this card
// adds a labelled header + the Confirm/Discard buttons. onConfirm receives the
// WHOLE pending_action object so the backend can read its action_type.
function prettyActionType(actionType) {
  if (!actionType) return 'Pending Action';
  return actionType
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

function GenericPendingCard({ pending, onConfirm, onDiscard }) {
  const [submitting, setSubmitting] = useState(false);
  const p = pending?.payload || {};

  const handleConfirm = async () => {
    setSubmitting(true);
    try {
      await onConfirm(pending); // send the whole pending_action (carries action_type)
    } finally {
      setSubmitting(false);
    }
  };

  // A few key fields, shown only if present, so the card is self-explanatory.
  const summary = [
    p.product_name && ['Product', p.product_name],
    p.quantity_to_produce != null && ['Quantity', `${p.quantity_to_produce} ${p.unit_of_measure || 'pcs'}`],
    p.assigned_to_name && ['Assigned to', p.assigned_to_name],
    p.deadline && ['Deadline', String(p.deadline).slice(0, 10)],
  ].filter(Boolean);

  return (
    <div className="chat-action-card">
      <div className="chat-action-header">
        <Badge variant="amber">Pending Action</Badge>
        <span className="chat-action-table">{prettyActionType(pending?.action_type)}</span>
      </div>

      {summary.length > 0 && (
        <div style={{ marginBottom: '14px', display: 'grid', gap: '8px' }}>
          {summary.map(([label, value]) => (
            <div key={label} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.86rem' }}>
              <span style={{ color: 'rgba(255,255,255,0.45)', fontWeight: 600 }}>{label}</span>
              <span style={{ color: '#f1f5f9', fontWeight: 600 }}>{value}</span>
            </div>
          ))}
        </div>
      )}

      <div className="chat-action-buttons">
        <Button variant="success" size="sm" icon={HiOutlineCheck} onClick={handleConfirm} disabled={submitting}>
          {submitting ? 'Creating…' : 'Confirm'}
        </Button>
        <Button variant="danger" size="sm" icon={HiOutlineXMark} onClick={onDiscard} disabled={submitting}>
          Discard
        </Button>
      </div>
    </div>
  );
}

// ─── Main ChatMessage component ───────────────────────────────────────────────
// Render a teach_hint, turning phrases after "Try:" or in 'single quotes' into
// clickable links that send that phrase as a new chat message.
function renderTeachHint(hint, sendMessage) {
  if (!hint) return null;
  const parts = hint.split(/(Try: '[^']+'|'[^']+')/g);
  return parts.map((part, i) => {
    const tryMatch = part.match(/^Try: '([^']+)'$/);
    const quoteMatch = part.match(/^'([^']+)'$/);
    const clickableText = tryMatch?.[1] || quoteMatch?.[1];
    if (clickableText) {
      return (
        <span
          key={i}
          role="button"
          tabIndex={0}
          onClick={() => sendMessage(clickableText)}
          onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sendMessage(clickableText); } }}
          style={{
            color: '#5DCAA5', cursor: 'pointer', textDecoration: 'underline',
            textDecorationStyle: 'dotted', fontStyle: 'normal', fontWeight: 500,
          }}
          title={`Click to send: "${clickableText}"`}
        >
          {tryMatch ? `Try: "${clickableText}"` : `"${clickableText}"`}
        </span>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

// ─── Thumbs-down feedback control ─────────────────────────────────────────────
// Hover-reveal 👎 at the bottom-right of an assistant bubble. Click opens an inline
// panel (no modal) to pick what was wrong + optional details. Flagged state is
// ephemeral local state keyed off the message — the permanent record lives in the DB.
const FEEDBACK_OPTIONS = [
  { value: 'wrong_answer',   label: 'Wrong answer — the facts were incorrect' },
  { value: 'wrong_table',    label: 'Searched wrong table — looked in the wrong module' },
  { value: 'not_understood', label: "Didn't understand — couldn't parse what I was asking" },
  { value: 'hallucinated',   label: "Made something up — invented data that doesn't exist" },
  { value: 'other',          label: 'Other' },
];

function FeedbackControl({ message }) {
  const submitFeedback = useChatStore((s) => s.submitFeedback);
  const [open, setOpen] = useState(false);
  const [flagged, setFlagged] = useState(false);
  const [selected, setSelected] = useState('wrong_answer');
  const [comment, setComment] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState(false);

  const handleSubmit = async () => {
    setSubmitting(true);
    await submitFeedback(message.id, selected, comment);
    setSubmitting(false);
    setSubmitted(true);
    // After a brief thank-you, collapse the panel and show the permanent Flagged pill.
    setTimeout(() => { setOpen(false); setSubmitted(false); setFlagged(true); }, 2000);
  };

  if (flagged) {
    return (
      <div className="chat-feedback-flagged" aria-live="polite">✓ Flagged</div>
    );
  }

  return (
    <div className="chat-feedback">
      {!open && (
        <button
          type="button"
          className="chat-feedback-btn"
          aria-label="Flag this response as unhelpful"
          title="This response was unhelpful"
          onClick={() => setOpen(true)}
        >
          <ThumbsDown className="w-3.5 h-3.5" />
        </button>
      )}

      <div className={`chat-feedback-panel ${open ? 'open' : ''}`}>
        {open && (
          submitted ? (
            <div className="chat-feedback-thanks">✓ Thank you, your feedback was recorded</div>
          ) : (
            <>
              <div className="chat-feedback-title">What was wrong with this response?</div>
              <div className="chat-feedback-options">
                {FEEDBACK_OPTIONS.map((opt) => (
                  <label key={opt.value} className="chat-feedback-option">
                    <input
                      type="radio"
                      name={`fb-${message.id}`}
                      value={opt.value}
                      checked={selected === opt.value}
                      onChange={() => setSelected(opt.value)}
                    />
                    <span>{opt.label}</span>
                  </label>
                ))}
              </div>
              <textarea
                className="chat-feedback-comment"
                placeholder="Add details (optional)"
                maxLength={200}
                value={comment}
                onChange={(e) => setComment(e.target.value)}
              />
              <div className="chat-feedback-actions">
                <button
                  type="button"
                  className="chat-feedback-submit"
                  disabled={submitting}
                  onClick={handleSubmit}
                >
                  {submitting ? 'Submitting…' : 'Submit feedback'}
                </button>
                <button
                  type="button"
                  className="chat-feedback-cancel"
                  onClick={() => setOpen(false)}
                >
                  Cancel
                </button>
              </div>
            </>
          )
        )}
      </div>
    </div>
  );
}

export default function ChatMessage({ message, pendingAction, onConfirm, onDiscard, onClose, onDownloadPdf, pdfLoading, onOpenForm }) {
  const isUser = message.role === 'user';
  const sendMessage = useChatStore((s) => s.sendMessage);

  // Determine which HITL form mode to render
  const isBatchOCR =
    !isUser &&
    message.payload &&
    pendingAction &&
    message.payload.target_table === 'batch_inventory' &&
    Array.isArray(message.payload.data);

  return (
    <div className={`chat-msg ${isUser ? 'chat-msg-user' : 'chat-msg-assistant'}`}>
      {!isUser && (
        <div className="chat-msg-avatar assistant-avatar"><Bot className="w-5 h-5" /></div>
      )}

      <div className="chat-msg-content">
        {/* Intent badge */}
        {!isUser && message.intent && message.intent !== 'chat' && (
          <Badge
            variant={message.intent === 'read_db' ? 'blue' : message.intent === 'open_form' ? 'blue' : 'amber'}
            size="sm"
          >
            <span className="flex items-center gap-1">
              {message.intent === 'read_db'
                ? <><BarChart2 className="w-3.5 h-3.5" /> Database Query</>
                : message.intent === 'open_form'
                  ? <><SquarePen className="w-3.5 h-3.5" /> Form Action</>
                  : <><PenLine className="w-3.5 h-3.5" /> Database Modify</>}
            </span>
          </Badge>
        )}

        {/* Proactive alerts banner — handles both old list[str] and new list[dict] schema */}
        {!isUser && message.proactive_alerts && message.proactive_alerts.length > 0 && (
          <div className="proactive-alert-banner">
            <div className="proactive-alert-title">⚠️ Inventory Alerts</div>
            {message.proactive_alerts.map((alert, i) => {
              const text = alert && typeof alert === 'object' ? (alert.message ?? JSON.stringify(alert)) : String(alert ?? '');
              const sev = alert?.severity ?? 'warning';
              return (
                <div key={i} className={`proactive-alert-item proactive-alert-${sev}`}>
                  {sev === 'critical' ? '🔴' : '🟡'} {text}
                </div>
              );
            })}
          </div>
        )}

        <div className={`chat-msg-bubble ${isUser ? 'user-bubble' : 'assistant-bubble'}`}>
          {isUser ? (
            <p>{message.content}</p>
          ) : (
            <div className="markdown-body" style={{ fontSize: '0.92rem', lineHeight: 1.7 }}>
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  table: ({ node, ...props }) => (
                    <div className="chat-table-wrap">
                      <table
                        className="chat-data-table"
                        style={{ borderCollapse: 'collapse', width: '100%', marginBottom: '12px', fontSize: '0.85rem' }}
                        {...props}
                      />
                    </div>
                  ),
                  th: ({ node, ...props }) => (
                    <th
                      style={{ border: '1px solid rgba(255, 255, 255, 0.12)', padding: '8px 12px', background: 'rgba(255, 255, 255, 0.06)', textAlign: 'left', fontWeight: 700 }}
                      {...props}
                    />
                  ),
                  td: ({ node, ...props }) => (
                    <td style={{ border: '1px solid rgba(255, 255, 255, 0.08)', padding: '7px 12px' }} {...props} />
                  ),
                  p: ({ node, ...props }) => <p {...props} />,
                  strong: ({ node, ...props }) => <strong {...props} />,
                }}
              >
                {message.content}
              </ReactMarkdown>
            </div>
          )}

        </div>

        {/* Teaching hint — subtle purple tip below the response */}
        {!isUser && message.teach_hint && (
          <div
            aria-label={`Tip: ${message.teach_hint}`}
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: 6,
              marginTop: 8,
              padding: '8px 12px',
              background: 'rgba(83, 74, 183, 0.08)',
              border: '1px solid rgba(175, 169, 236, 0.2)',
              borderRadius: 8,
              maxWidth: '90%',
            }}
          >
            <span style={{ fontSize: 14, flexShrink: 0 }}>💡</span>
            <span style={{ fontSize: 12, color: '#AFA9EC', lineHeight: 1.5, fontStyle: 'italic' }}>
              {renderTeachHint(message.teach_hint, sendMessage)}
            </span>
          </div>
        )}

        {/* Structured data table with backend PDF download button */}
        {!isUser && message.table_data && (
          <DataTable tableData={message.table_data} fileUrl={message.file_url || null} />
        )}

        {/* Standalone backend PDF link — shown only when there is no table_data */}
        {!isUser && message.file_url && !message.table_data && (
          <div style={{ marginTop: '4px' }}>
            <a
              href={`${API_BASE}${message.file_url}`}
              onClick={async (e) => {
                // Protected endpoint — fetch with the bearer token and download
                // as a blob (a plain href cannot send the Authorization header).
                e.preventDefault();
                try {
                  const r = await fetch(`${API_BASE}${message.file_url}`, { headers: authHeaders() });
                  if (!r.ok) throw new Error(`Download failed: ${r.status}`);
                  const blob = await r.blob();
                  const blobUrl = window.URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = blobUrl;
                  a.download = message.file_url.split('/').pop() || 'report.pdf';
                  document.body.appendChild(a);
                  a.click();
                  document.body.removeChild(a);
                  window.URL.revokeObjectURL(blobUrl);
                } catch (err) {
                  console.error('[ChatMessage] PDF download error:', err);
                }
              }}
              style={{
                display: 'inline-block',
                padding: '7px 16px',
                background: '#1565c0',
                color: '#fff',
                borderRadius: '7px',
                textDecoration: 'none',
                fontSize: '0.82rem',
                fontWeight: 700,
              }}
            >
              ⬇ Download PDF Report
            </a>
          </div>
        )}

        {/* HITL action card — OCR batch mode OR single-item chat mode */}
        {!isUser && message.payload && pendingAction && (
          isBatchOCR
            ? <BatchReceiptForm payload={message.payload} onConfirm={onConfirm} onDiscard={onDiscard} />
            : <SingleItemForm payload={message.payload} onConfirm={onConfirm} onDiscard={onDiscard} onClose={onClose} />
        )}

        {/* Generic pending-action card — production orders and any future
            pending_action intent (preview text is shown in the bubble above). */}
        {!isUser && message.pendingActionData && pendingAction && (
          <GenericPendingCard pending={message.pendingActionData} onConfirm={onConfirm} onDiscard={onDiscard} />
        )}

        {/* Inline form card — renders fields directly in chat */}
        {!isUser && message.intent === 'open_form' && (
          <InlineFormCard
            form={message.form}
            prefilledData={message.prefilled_data}
          />
        )}

        {/* Thumbs-down feedback — assistant text responses only (not HITL cards) */}
        {!isUser && message.content && !message.payload && !message.pendingActionData && message.intent !== 'open_form' && (
          <FeedbackControl message={message} />
        )}

        <span className="chat-msg-time">{formatTime(message.timestamp)}</span>
      </div>

      {isUser && (
        <div className="chat-msg-avatar user-avatar">U</div>
      )}
    </div>
  );
}

// ─── formatTableData — clean up columns before rendering ─────────────────────
// Only hides columns that are internal/technical and never useful to display.
// Sales-specific columns (Sale Id, Item Id, Tax Rate, Discount Applied, etc.)
// are intentionally preserved so the full sales report is visible.
function formatTableData(tableData) {
  if (!tableData?.columns || !tableData?.rows) return tableData;

  // Guard: if the backend returned a flat 1D array instead of 2D, wrap it.
  const safeRows = Array.isArray(tableData.rows[0])
    ? tableData.rows
    : tableData.rows.length > 0 ? [tableData.rows] : [];

  // Columns to hide from the rendered table (UI-only / computed duplicates)
  const HIDDEN = new Set([
    'subtotal', 'tax amount', 'grand total', 'pdf filename', 'hashed password',
  ]);

  const keepIdx = tableData.columns
    .map((col, i) => ({ col: col.toLowerCase(), i }))
    .filter(({ col }) => !HIDDEN.has(col))
    .map(({ i }) => i);

  let cols = keepIdx.map((i) => tableData.columns[i]);
  let rows = safeRows.map((r) => keepIdx.map((i) => r[i]));

  // Strip time portion from date columns — show YYYY-MM-DD only
  rows = rows.map((row) =>
    row.map((cell, ci) => {
      if (
        cols[ci].toLowerCase().includes('date') &&
        typeof cell === 'string' &&
        cell.length > 10
      ) {
        return cell.replace('T', ' ').slice(0, 10);
      }
      return cell;
    })
  );

  // Move 'Item Name' to the first column if present
  const itemIdx = cols.findIndex((c) => c.toLowerCase() === 'item name');
  if (itemIdx > 0) {
    cols = [cols[itemIdx], ...cols.filter((_, i) => i !== itemIdx)];
    rows = rows.map((r) => [r[itemIdx], ...r.filter((_, i) => i !== itemIdx)]);
  }

  // Null/empty → "Uncategorized"; floating-point numbers → 2 decimal places
  rows = rows.map((row) =>
    row.map((cell) => {
      // Null, undefined, empty string, or bare dash → Uncategorized
      if (cell === null || cell === undefined || cell === '' || cell === '—') {
        return 'Uncategorized';
      }
      // JS number with a fractional part
      if (typeof cell === 'number' && !Number.isInteger(cell)) {
        return String(parseFloat(cell.toFixed(2)));
      }
      // Numeric string that contains a decimal point (e.g. "523223.38999999996")
      if (typeof cell === 'string' && /^-?\d+\.\d+$/.test(cell.trim())) {
        return String(parseFloat(parseFloat(cell).toFixed(2)));
      }
      return cell;
    })
  );

  return { ...tableData, columns: cols, rows };
}

// ─── DataTable — renders structured query results with backend PDF export ─────
function DataTable({ tableData, fileUrl }) {
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState(null);
  const formatted = formatTableData(tableData);
  if (!formatted?.columns || !formatted?.rows) return null;

  const isEmpty = formatted.rows.length === 0;

  // Detect if this is a sales report to apply special styling
  const isSalesReport = formatted.title?.toLowerCase().includes('sale');

  const handleDownloadPDF = async () => {
    setPdfLoading(true);
    setPdfError(null);
    try {
      let url = fileUrl;
      if (!url) {
        // No pre-generated URL — ask backend to generate now
        // For PDF generation, pass ALL original columns (unfiltered) so the report
        // includes every field including Sale Id, Item Id, Tax Rate, Discount Applied
        const res = await fetch(`${API_BASE}/api/reports/generate`, {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({
            title: formatted.title || 'Report',
            columns: formatted.columns,
            rows: formatted.rows,
            summary_lines: formatted.summary_lines || [],
          }),
        });
        const result = await res.json();
        if (!result.pdf_url) throw new Error('Backend did not return a PDF URL');
        url = result.pdf_url;
      }
      // Stream the file as a blob download
      const fileRes = await fetch(`${API_BASE}${url}`, { headers: authHeaders() });
      if (!fileRes.ok) throw new Error(`PDF fetch failed: ${fileRes.status}`);
      const blob = await fileRes.blob();
      const blobUrl = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = blobUrl;
      a.download = (formatted.title || 'report').replace(/[^a-z0-9]/gi, '_').toLowerCase() + '.pdf';
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(blobUrl);
    } catch (err) {
      console.error('[DataTable] PDF download failed:', err);
      setPdfError('PDF generation failed. Please try again.');
    } finally {
      setPdfLoading(false);
    }
  };

  return (
    <div style={{ marginTop: '14px' }}>
      {/* Empty-state: database returned 0 rows */}
      {isEmpty ? (
        <div style={{
          padding: '20px 18px',
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid rgba(255,255,255,0.08)',
          borderRadius: '10px',
          textAlign: 'center',
          marginBottom: '10px',
        }}>
          <div style={{ fontSize: '1.6rem', marginBottom: '8px' }}>📭</div>
          <div style={{ fontWeight: 600, fontSize: '0.9rem', color: 'rgba(255,255,255,0.7)', marginBottom: '4px' }}>
            No records found for this query
          </div>
          <div style={{ fontSize: '0.78rem', color: 'rgba(255,255,255,0.35)' }}>
            Try adjusting your search terms or date range.
          </div>
        </div>
      ) : (
        <>
      {/* Table header row: title + small inline download button */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: '10px',
        paddingBottom: '8px',
        borderBottom: '1px solid rgba(255,255,255,0.08)',
      }}>
        <span style={{
          fontWeight: 700,
          fontSize: '0.82rem',
          color: isSalesReport ? '#93c5fd' : 'rgba(255,255,255,0.7)',
          textTransform: 'uppercase',
          letterSpacing: '0.06em',
          display: 'flex',
          alignItems: 'center',
          gap: '6px',
        }}>
          {isSalesReport && <span style={{ fontSize: '0.9rem' }}>📊</span>}
          {formatted.title}
        </span>
        <span style={{
          fontSize: '0.72rem',
          color: 'rgba(255,255,255,0.35)',
          fontWeight: 500,
        }}>
          {formatted.rows.length} record{formatted.rows.length !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Scrollable table */}
      <div style={{ overflowX: 'auto', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem', minWidth: '600px' }}>
          <thead>
            <tr style={{
              background: isSalesReport
                ? 'linear-gradient(90deg, rgba(30,64,175,0.6), rgba(67,56,202,0.6))'
                : 'rgba(255,255,255,0.08)',
            }}>
              {formatted.columns.map((col, i) => (
                <th
                  key={i}
                  style={{
                    padding: '9px 12px',
                    textAlign: 'left',
                    fontWeight: 700,
                    whiteSpace: 'nowrap',
                    fontSize: '0.72rem',
                    textTransform: 'uppercase',
                    letterSpacing: '0.06em',
                    borderBottom: isSalesReport ? '2px solid rgba(99,102,241,0.4)' : '2px solid rgba(255,255,255,0.12)',
                    color: isSalesReport ? '#a5b4fc' : 'rgba(255,255,255,0.85)',
                  }}
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {formatted.rows.map((row, ri) => (
              <tr
                key={ri}
                style={{
                  background: ri % 2 === 0 ? 'rgba(255,255,255,0.03)' : 'transparent',
                  transition: 'background 0.15s',
                }}
                onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(99,102,241,0.08)'; }}
                onMouseLeave={(e) => { e.currentTarget.style.background = ri % 2 === 0 ? 'rgba(255,255,255,0.03)' : 'transparent'; }}
              >
                {row.map((cell, ci) => (
                  <td
                    key={ci}
                    style={{
                      padding: '7px 12px',
                      borderBottom: '1px solid rgba(255,255,255,0.05)',
                      color: 'rgba(255,255,255,0.82)',
                      verticalAlign: 'top',
                      fontSize: '0.83rem',
                    }}
                  >
                    {cell ?? '—'}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Summary lines */}
      {formatted.summary_lines?.length > 0 && (
        <div style={{
          marginTop: '8px',
          padding: '8px 12px',
          background: 'rgba(21,101,192,0.15)',
          borderRadius: '6px',
          borderLeft: '3px solid #3b82f6',
        }}>
          {formatted.summary_lines.map((line, i) => (
            <div key={i} style={{ fontSize: '0.8rem', fontWeight: 600, color: 'rgba(255,255,255,0.8)' }}>{line}</div>
          ))}
        </div>
      )}
        </>
      )}

      {/* ── Prominent Download PDF button — always visible below the table ── */}
      <div style={{
        marginTop: '14px',
        padding: '14px 18px',
        background: 'rgba(30,64,175,0.12)',
        border: '1px solid rgba(99,102,241,0.25)',
        borderRadius: '10px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: '12px',
        flexWrap: 'wrap',
      }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: '0.85rem', color: '#e2e8f0', marginBottom: '2px' }}>
            📄 {isSalesReport ? 'Sales Report PDF' : 'Download Report'}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'rgba(255,255,255,0.4)' }}>
            {isSalesReport
              ? 'Export this sales data as a formatted PDF with all columns'
              : 'Export this report as a formatted PDF document'}
          </div>
        </div>
        <button
          id="download-pdf-btn"
          onClick={handleDownloadPDF}
          disabled={pdfLoading}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            padding: '10px 22px',
            background: pdfLoading
              ? 'rgba(99,102,241,0.3)'
              : 'linear-gradient(135deg, #3b82f6, #6366f1)',
            color: '#fff',
            border: 'none',
            borderRadius: '8px',
            cursor: pdfLoading ? 'not-allowed' : 'pointer',
            fontSize: '0.85rem',
            fontWeight: 700,
            whiteSpace: 'nowrap',
            boxShadow: pdfLoading ? 'none' : '0 4px 14px rgba(99,102,241,0.35)',
            transition: 'all 0.2s ease',
            letterSpacing: '0.01em',
          }}
          onMouseEnter={(e) => {
            if (!pdfLoading) {
              e.currentTarget.style.transform = 'translateY(-1px)';
              e.currentTarget.style.boxShadow = '0 6px 20px rgba(99,102,241,0.5)';
            }
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.transform = 'translateY(0)';
            e.currentTarget.style.boxShadow = pdfLoading ? 'none' : '0 4px 14px rgba(99,102,241,0.35)';
          }}
        >
          {pdfLoading ? (
            <>
              <span style={{ display: 'inline-block', animation: 'spin 1s linear infinite', fontSize: '0.9rem' }}>⏳</span>
              Generating PDF…
            </>
          ) : (
            <>
              <span style={{ fontSize: '1rem' }}>⬇</span>
              Download PDF
            </>
          )}
        </button>
      </div>

      {/* Error message */}
      {pdfError && (
        <div style={{
          marginTop: '8px',
          padding: '8px 12px',
          background: 'rgba(239,68,68,0.12)',
          border: '1px solid rgba(239,68,68,0.3)',
          borderRadius: '6px',
          fontSize: '0.8rem',
          color: '#fca5a5',
        }}>
          ⚠️ {pdfError}
        </div>
      )}
    </div>
  );
}
