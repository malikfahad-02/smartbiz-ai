import { useState, useEffect } from 'react';
import { Bot, Info, BarChart2, PenLine, SquarePen } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import Badge from '@/components/UI/Badge';
import Button from '@/components/UI/Button';
import { HiOutlineCheck, HiOutlineXMark } from 'react-icons/hi2';
import './ChatMessage.css';

function formatTime(ts) {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ─── Inline helper: single field input ───────────────────────────────────────
﻿function FieldInput({ fieldKey, value, onChange }) {
  const isDateField   = fieldKey.toLowerCase().includes('date');
  const isBoolField   = typeof value === 'boolean' || fieldKey === 'is_active' || fieldKey === 'is_paid_leave';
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
        </div>
      ))}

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

  const [formData, setFormData] = useState(() => {
    const raw = payload?.new_data || payload?.data || {};
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
    return Object.fromEntries(Object.entries(raw).filter(([k]) => !k.startsWith('_')));
  });

  const [customers, setCustomers]     = useState([]);
  const [customerId, setCustomerId]   = useState(payload?.data?.customer_id ?? '');
  const [taxRate, setTaxRate]         = useState(payload?.data?.tax_rate ?? 0);
  const [discountPct, setDiscountPct] = useState(payload?.data?.discount_applied ?? 0);
  const [pdfUrl, setPdfUrl]           = useState(null);

  // Fetch customer list only for sales
  useEffect(() => {
    if (!isSale) return;
    fetch('http://localhost:8000/api/customers')
      .then((r) => r.json())
      .then((data) => setCustomers(Array.isArray(data) ? data : []))
      .catch((err) => console.warn('[SingleItemForm] customers fetch failed:', err));
  }, [isSale]);

  // Reactive totals — recalculate whenever any pricing input changes
  const [totals, setTotals] = useState({ subtotal: 0, discountAmt: 0, taxAmt: 0, grandTotal: 0 });
  useEffect(() => {
    const qty      = parseFloat(formData?.quantity_sold ?? formData?.quantity ?? 0);
    const price    = parseFloat(formData?.unit_price    ?? formData?.unit_cost ?? 0);
    const sub      = Math.round(qty * price * 100) / 100;
    const disc     = Math.round(sub * (parseFloat(discountPct) / 100) * 100) / 100;
    const taxable  = sub - disc;
    const tax      = Math.round(taxable * (parseFloat(taxRate) / 100) * 100) / 100;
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
          customer_id:      customerId || null,
          tax_rate:         parseFloat(taxRate)     || 0,
          discount_applied: parseFloat(discountPct) || 0,
          sale_price:       totals.grandTotal,  // always a clean float, never a formatted string
        },
      };
      try {
        const res = await fetch('http://localhost:8000/api/execute-action', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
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
          const rawVal = formData[key];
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
        </>
      )}

      {/* PDF Download (appears only after a successful sale with pdf_url) */}
      {pdfUrl && (
        <div style={{ marginBottom: '14px', padding: '14px 16px', background: 'rgba(16,185,129,0.08)', borderRadius: '10px', border: '1px solid rgba(16,185,129,0.25)' }}>
          <p style={{ margin: '0 0 12px', fontWeight: 600, color: '#34d399', fontSize: '0.9rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
            Sale confirmed! Your invoice is ready.
          </p>
          <a
            href={pdfUrl}
            target="_blank"
            rel="noopener noreferrer"
            download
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

// ─── Open Form action card ─────────────────────────────────────────────────────
const FORM_LABELS = {
  add_inventory: 'Add Inventory Item',
  add_employee:  'Add Employee',
  add_sale:      'Record Sale',
  add_finance:   'Add Finance Entry',
  add_leave:     'Submit Leave Request',
  add_customer:  'Add Customer',
};

function OpenFormCard({ form, prefilledData, onOpenForm }) {
  const label = FORM_LABELS[form] || 'Open Form';
  const hasPreFill = prefilledData && Object.keys(prefilledData).length > 0;
  return (
    <div className="chat-action-card" style={{ marginTop: '10px' }}>
      <div className="chat-action-header">
        <Badge variant="blue">Form</Badge>
        <span className="chat-action-table">{label}</span>
      </div>
      {hasPreFill && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', margin: '8px 0' }}>
          {Object.entries(prefilledData).map(([k, v]) => (
            <span key={k} style={{
              background: 'rgba(59,130,246,0.15)',
              border: '1px solid rgba(59,130,246,0.3)',
              borderRadius: '6px', padding: '3px 9px',
              fontSize: '0.8rem', color: '#93c5fd',
            }}>
              {k.replace(/_/g, ' ')}: <strong>{String(v)}</strong>
            </span>
          ))}
        </div>
      )}
      <p style={{ fontSize: '0.85rem', color: 'rgba(255,255,255,0.55)', margin: '6px 0 12px' }}>
        Click below to open the form{hasPreFill ? ' — known fields are pre-filled' : ''}.
      </p>
      <div className="chat-action-buttons">
        <Button variant="success" size="sm" icon={SquarePen} onClick={() => onOpenForm?.(form, prefilledData)}>
          Open {label}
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

// ─── Main ChatMessage component ───────────────────────────────────────────────
export default function ChatMessage({ message, pendingAction, onConfirm, onDiscard, onClose, onDownloadPdf, pdfLoading, onOpenForm }) {
  const isUser = message.role === 'user';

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
              const sev  = alert?.severity ?? 'warning';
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

          {!isUser && message.table_data && (
            <DataTable tableData={message.table_data} onDownloadPdf={onDownloadPdf} pdfLoading={pdfLoading} />
          )}

          {!isUser && message.file_url && (
            <div style={{ marginTop: '10px' }}>
              <button
                onClick={async () => {
                  try {
                    const res = await fetch(`http://localhost:8000${message.file_url}`);
                    const blob = await res.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = message.file_url.split('/').pop() || 'report.pdf';
                    document.body.appendChild(a);
                    a.click();
                    a.remove();
                    window.URL.revokeObjectURL(url);
                  } catch (err) {
                    console.error('Download failed', err);
                  }
                }}
                style={{
                  padding: '7px 16px',
                  background: '#1565c0',
                  color: '#fff',
                  border: 'none',
                  borderRadius: '7px',
                  cursor: 'pointer',
                  fontSize: '0.82rem',
                  fontWeight: 700,
                }}
              >
                ⬇ Download PDF Report
              </button>
            </div>
          )}
        </div>

        {/* HITL action card — OCR batch mode OR single-item chat mode */}
        {!isUser && message.payload && pendingAction && (
          isBatchOCR
            ? <BatchReceiptForm payload={message.payload} onConfirm={onConfirm} onDiscard={onDiscard} />
            : <SingleItemForm   payload={message.payload} onConfirm={onConfirm} onDiscard={onDiscard} onClose={onClose} />
        )}

        {/* Open Form action card */}
        {!isUser && message.intent === 'open_form' && (
          <OpenFormCard
            form={message.form}
            prefilledData={message.prefilled_data}
            onOpenForm={onOpenForm}
          />
        )}

        <span className="chat-msg-time">{formatTime(message.timestamp)}</span>
      </div>

      {isUser && (
        <div className="chat-msg-avatar user-avatar">U</div>
      )}
    </div>
  );
}

function DataTable({ tableData, onDownloadPdf, pdfLoading }) {
  if (!tableData?.columns || !tableData?.rows) return null;
  return (
    <div style={{ marginTop: '12px', overflowX: 'auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <span style={{ fontWeight: 700, fontSize: '0.82rem', color: 'rgba(255,255,255,0.7)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
          {tableData.title}
        </span>
        {onDownloadPdf && (
          <button
            onClick={() => onDownloadPdf(tableData)}
            disabled={pdfLoading}
            style={{
              padding: '5px 12px',
              background: pdfLoading ? '#555' : '#1565c0',
              color: '#fff',
              border: 'none',
              borderRadius: '6px',
              cursor: pdfLoading ? 'not-allowed' : 'pointer',
              fontSize: '0.76rem',
              fontWeight: 600,
              whiteSpace: 'nowrap',
            }}
          >
            {pdfLoading ? '\u23f3 Generating\u2026' : '\u2b07 Download PDF'}
          </button>
        )}
      </div>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
        <thead>
          <tr style={{ background: 'rgba(255,255,255,0.1)' }}>
            {tableData.columns.map((col, i) => (
              <th
                key={i}
                style={{
                  padding: '7px 10px',
                  textAlign: 'left',
                  fontWeight: 700,
                  whiteSpace: 'nowrap',
                  fontSize: '0.75rem',
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                  borderBottom: '2px solid rgba(255,255,255,0.15)',
                  color: 'rgba(255,255,255,0.9)',
                }}
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tableData.rows.map((row, ri) => (
            <tr key={ri} style={{ background: ri % 2 === 0 ? 'rgba(255,255,255,0.04)' : 'transparent' }}>
              {row.map((cell, ci) => (
                <td
                  key={ci}
                  style={{
                    padding: '6px 10px',
                    borderBottom: '1px solid rgba(255,255,255,0.06)',
                    color: 'rgba(255,255,255,0.85)',
                    verticalAlign: 'top',
                  }}
                >
                  {cell ?? '\u2014'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {tableData.summary_lines?.length > 0 && (
        <div style={{ marginTop: '8px', padding: '8px 10px', background: 'rgba(21,101,192,0.2)', borderRadius: '6px', borderLeft: '3px solid #1565c0' }}>
          {tableData.summary_lines.map((line, i) => (
            <div key={i} style={{ fontSize: '0.8rem', fontWeight: 600, color: 'rgba(255,255,255,0.85)' }}>{line}</div>
          ))}
        </div>
      )}
    </div>
  );
}
