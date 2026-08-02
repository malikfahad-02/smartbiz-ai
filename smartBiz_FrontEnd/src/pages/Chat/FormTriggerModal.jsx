/**
 * FormTriggerModal.jsx
 * Full-screen overlay modal triggered when the chat AI returns `open_form` intent.
 * Renders the appropriate input form pre-filled with any data the AI extracted,
 * then submits directly to the execute-action API endpoint.
 */

import { useState } from 'react';
import { authHeaders } from '@/services/api';
import { HiOutlineXMark, HiOutlineCheck } from 'react-icons/hi2';
import toast from 'react-hot-toast';

// ── Per-form field configuration ─────────────────────────────────────────────
const FORM_CONFIG = {
  add_inventory: {
    title: 'Add Inventory Item',
    table: 'inventory_items',
    action: 'INSERT',
    fields: [
      { key: 'item_name',     label: 'Item Name',      type: 'text',   required: true },
      { key: 'sku',           label: 'SKU',             type: 'text',   placeholder: 'e.g. MOBILE-001' },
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
      { key: 'full_name',    label: 'Full Name',     type: 'text',    required: true },
      { key: 'department',   label: 'Department',    type: 'text' },
      { key: 'base_salary',  label: 'Base Salary ($)', type: 'number', defaultValue: 0 },
      { key: 'joining_date', label: 'Joining Date',  type: 'date' },
      { key: 'is_active',    label: 'Active',        type: 'boolean', defaultValue: true },
    ],
  },
  add_sale: {
    title: 'Record Sale',
    table: 'sale_records',
    action: 'INSERT',
    fields: [
      { key: 'item_name',      label: 'Item Name',       type: 'text',   required: true },
      { key: 'quantity_sold',  label: 'Quantity Sold',   type: 'number', defaultValue: 1 },
      { key: 'unit_price',     label: 'Unit Price ($)',  type: 'number', defaultValue: 0 },
      { key: 'customer_name',  label: 'Customer Name',  type: 'text' },
      { key: 'sale_date',      label: 'Sale Date',       type: 'date' },
    ],
  },
  add_finance: {
    title: 'Add Finance Entry',
    table: 'finance_entries',
    action: 'INSERT',
    fields: [
      { key: 'entry_type',        label: 'Type',         type: 'select',  options: ['REVENUE', 'EXPENSE'], required: true },
      { key: 'amount',            label: 'Amount ($)',   type: 'number',  defaultValue: 0 },
      { key: 'expense_category',  label: 'Category',    type: 'text' },
      { key: 'description',       label: 'Description', type: 'textarea' },
      { key: 'entry_date',        label: 'Date',         type: 'date' },
    ],
  },
  add_leave: {
    title: 'Submit Leave Request',
    table: 'leave_requests',
    action: 'INSERT',
    fields: [
      { key: 'employee_name', label: 'Employee Name', type: 'text', required: true },
      { key: 'start_date',    label: 'Start Date',    type: 'date', required: true },
      { key: 'end_date',      label: 'End Date',      type: 'date', required: true },
      { key: 'reason',        label: 'Reason',        type: 'textarea' },
      { key: 'is_paid_leave', label: 'Paid Leave',    type: 'boolean', defaultValue: false },
    ],
  },
  add_customer: {
    title: 'Add Customer',
    table: 'customers',
    action: 'INSERT',
    fields: [
      { key: 'full_name',    label: 'Full Name',    type: 'text', required: true },
      { key: 'email',        label: 'Email',        type: 'email' },
      { key: 'phone',        label: 'Phone',        type: 'text' },
      { key: 'company_name', label: 'Company',      type: 'text' },
      { key: 'address',      label: 'Address',      type: 'text' },
    ],
  },
  mark_attendance: {
    title: 'Mark Attendance',
    table: 'attendance_logs',
    action: 'INSERT',
    fields: [
      { key: 'employee_name', label: 'Employee Name', type: 'text', required: true },
      { key: 'date',          label: 'Date',          type: 'date', required: true },
      { key: 'status',        label: 'Status',        type: 'select', options: ['Present', 'Absent', 'Leave'], required: true },
    ],
  },
};

// ── Reusable single-field renderer ───────────────────────────────────────────
function FormField({ field, value, onChange }) {
  const inputStyle = {
    width: '100%', padding: '9px 12px', borderRadius: '8px', boxSizing: 'border-box',
    border: '1.5px solid rgba(255,255,255,0.12)', fontSize: '0.92rem',
    background: '#1a2235', color: '#ffffff', outline: 'none',
    resize: field.type === 'textarea' ? 'vertical' : undefined,
    minHeight: field.type === 'textarea' ? '72px' : undefined,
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
            position: 'relative', transition: 'background 0.2s', flexShrink: 0,
          }}
        >
          <div style={{
            width: '18px', height: '18px', borderRadius: '50%', background: '#fff',
            position: 'absolute', top: '3px', transition: 'left 0.2s',
            left: checked ? '23px' : '3px',
          }} />
        </div>
        <span style={{ fontSize: '0.9rem', color: '#e2e8f0' }}>{checked ? 'Yes' : 'No'}</span>
      </label>
    );
  }

  if (field.type === 'select') {
    return (
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        style={{ ...inputStyle, appearance: 'auto' }}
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
        style={inputStyle}
      />
    );
  }

  return (
    <input
      type={field.type || 'text'}
      value={value ?? ''}
      onChange={(e) => {
        const raw = e.target.value;
        if (field.type === 'number') {
          onChange(raw === '' ? '' : Number(raw));
        } else {
          onChange(raw);
        }
      }}
      placeholder={field.placeholder || ''}
      required={!!field.required}
      style={inputStyle}
    />
  );
}

// ── Main modal component ──────────────────────────────────────────────────────
export default function FormTriggerModal({ form, prefilledData = {}, onClose }) {
  const config = FORM_CONFIG[form];

  // Build initial form state from config defaults + pre-filled data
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
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState(false);

  const handleFieldChange = (key, value) => {
    setFormData((prev) => ({ ...prev, [key]: value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!config || isSubmitting) return;

    // Build clean data: omit empty strings for optional fields
    const data = {};
    for (const f of config.fields) {
      const v = formData[f.key];
      if (v !== '' && v !== null && v !== undefined) {
        data[f.key] = v;
      } else if (f.required) {
        toast.error(`${f.label} is required.`);
        return;
      }
    }

    setIsSubmitting(true);
    try {
      const payload = {
        action: config.action,
        target_table: config.table,
        data,
      };
      const res = await fetch(`${import.meta.env.VITE_API_BASE || 'http://localhost:8000'}/api/execute-action`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const result = await res.json();
      if (result.ok || result.success) {
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
        setSubmitted(true);
        toast.success(`${config.title} saved successfully!`);
      } else {
        toast.error(result.message || result.error || 'Save failed. Please try again.');
      }
    } catch (err) {
      console.error('[FormTriggerModal] submit error:', err);
      toast.error('Network error. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  // Backdrop click closes
  const handleBackdropClick = (e) => {
    if (e.target === e.currentTarget) onClose?.();
  };

  if (!config) {
    return null;
  }

  return (
    <div
      onClick={handleBackdropClick}
      style={{
        position: 'fixed', inset: 0, zIndex: 1000,
        background: 'rgba(0,0,0,0.65)', backdropFilter: 'blur(4px)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        padding: '20px',
      }}
    >
      <div
        style={{
          background: 'linear-gradient(135deg, #0f172a 0%, #1e2a3a 100%)',
          border: '1px solid rgba(255,255,255,0.1)',
          borderRadius: '16px',
          padding: '28px',
          width: '100%',
          maxWidth: '480px',
          maxHeight: '90vh',
          overflowY: 'auto',
          boxShadow: '0 24px 64px rgba(0,0,0,0.6)',
          position: 'relative',
        }}
      >
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '22px' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.2rem', fontWeight: 700, color: '#f1f5f9' }}>
              {config.title}
            </h2>
            <p style={{ margin: '4px 0 0', fontSize: '0.8rem', color: 'rgba(255,255,255,0.45)' }}>
              Fill in the details below and click Save.
            </p>
          </div>
          <button
            onClick={onClose}
            style={{
              background: 'transparent', border: 'none', cursor: 'pointer',
              color: 'rgba(255,255,255,0.5)', padding: '4px', borderRadius: '6px',
              display: 'flex', alignItems: 'center',
            }}
            aria-label="Close"
          >
            <HiOutlineXMark style={{ width: '20px', height: '20px' }} />
          </button>
        </div>

        {/* Success state */}
        {submitted ? (
          <div style={{
            textAlign: 'center', padding: '32px 16px',
            background: 'rgba(16,185,129,0.08)', borderRadius: '12px',
            border: '1px solid rgba(16,185,129,0.25)',
          }}>
            <div style={{ fontSize: '2.5rem', marginBottom: '12px' }}>✅</div>
            <p style={{ color: '#34d399', fontWeight: 700, fontSize: '1rem', margin: '0 0 8px' }}>
              {config.title} saved successfully!
            </p>
            <button
              onClick={onClose}
              style={{
                marginTop: '16px', padding: '9px 24px',
                background: 'linear-gradient(90deg, #3b82f6, #2563eb)',
                color: '#fff', border: 'none', borderRadius: '8px',
                cursor: 'pointer', fontWeight: 700, fontSize: '0.9rem',
              }}
            >
              Close
            </button>
          </div>
        ) : (
          /* Form */
          <form onSubmit={handleSubmit}>
            {config.fields.map((field) => (
              <div key={field.key} style={{ marginBottom: '16px' }}>
                <label style={{
                  display: 'block', marginBottom: '6px',
                  fontSize: '0.75rem', fontWeight: 600,
                  textTransform: 'uppercase', letterSpacing: '0.05em',
                  color: 'rgba(255,255,255,0.55)',
                }}>
                  {field.label}
                  {field.required && <span style={{ color: '#f87171', marginLeft: '4px' }}>*</span>}
                  {prefilledData?.[field.key] !== undefined && prefilledData[field.key] !== '' && (
                    <span style={{
                      marginLeft: '8px', fontSize: '0.68rem',
                      background: 'rgba(59,130,246,0.2)', color: '#93c5fd',
                      borderRadius: '4px', padding: '1px 5px',
                    }}>
                      pre-filled by AI
                    </span>
                  )}
                </label>
                <FormField
                  field={field}
                  value={formData[field.key]}
                  onChange={(v) => handleFieldChange(field.key, v)}
                />
              </div>
            ))}

            {/* Action buttons */}
            <div style={{ display: 'flex', gap: '10px', marginTop: '24px' }}>
              <button
                type="submit"
                disabled={isSubmitting}
                style={{
                  flex: 1, padding: '11px 0',
                  background: isSubmitting
                    ? 'rgba(59,130,246,0.4)'
                    : 'linear-gradient(90deg, #3b82f6, #2563eb)',
                  color: '#fff', border: 'none', borderRadius: '9px',
                  cursor: isSubmitting ? 'not-allowed' : 'pointer',
                  fontWeight: 700, fontSize: '0.9rem',
                  display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px',
                }}
              >
                <HiOutlineCheck style={{ width: '16px', height: '16px' }} />
                {isSubmitting ? 'Saving…' : 'Save'}
              </button>
              <button
                type="button"
                onClick={onClose}
                style={{
                  padding: '11px 20px',
                  background: 'transparent',
                  border: '1px solid rgba(255,255,255,0.12)',
                  borderRadius: '9px', cursor: 'pointer',
                  color: 'rgba(255,255,255,0.55)', fontWeight: 600, fontSize: '0.9rem',
                }}
              >
                Cancel
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
