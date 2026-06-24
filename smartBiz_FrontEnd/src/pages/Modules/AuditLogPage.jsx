/**
 * AuditLogPage.jsx
 * Admin-only, read-only view of the immutable audit trail (audit_log).
 * Every financial / inventory / HR write appends a row server-side; this page
 * just displays them with module + date-range filters and a before/after diff.
 */

import { useState, useEffect, useCallback, useMemo } from 'react';
import toast from 'react-hot-toast';
import {
  HiOutlineShieldCheck,
  HiOutlineArrowPath,
  HiOutlineMagnifyingGlass,
  HiOutlineEye,
  HiXMark,
} from 'react-icons/hi2';
import { getAuditLog } from '@/services/api';
import useAuthStore from '@/stores/authStore';
import Modal from '@/components/UI/Modal';
import Skeleton from '@/components/UI/Skeleton';
import './AuditLogPage.css';

const MODULES = [
  { value: '', label: 'All modules' },
  { value: 'inventory', label: 'Inventory' },
  { value: 'sales', label: 'Sales' },
  { value: 'finance', label: 'Finance' },
  { value: 'hr', label: 'HR' },
  { value: 'production', label: 'Production' },
  { value: 'scm', label: 'Supply Chain' },
  { value: 'auth', label: 'Auth' },
];

const DATE_RANGES = [
  { value: 'today', label: 'Today' },
  { value: 'this_week', label: 'This week' },
  { value: 'this_month', label: 'This month' },
  { value: 'all', label: 'All time' },
];

// Action → pill color class (see CSS). Falls back to gray.
function actionClass(action = '') {
  if (action === 'SALE_RECORDED') return 'pill-green';
  if (action === 'INVENTORY_DEDUCT_FIFO') return 'pill-amber';
  if (action.startsWith('EMPLOYEE_')) return 'pill-blue';
  if (action === 'BATCH_FINISHED') return 'pill-purple';
  if (action === 'PO_RECEIVED') return 'pill-teal';
  if (action.endsWith('_DELETE') || action === 'INVENTORY_DELETE') return 'pill-red';
  return 'pill-gray';
}

function fmtTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric',
    hour: 'numeric', minute: '2-digit', hour12: true,
  });
}

function truncate(text, n = 80) {
  if (!text) return '';
  return text.length > n ? `${text.slice(0, n)}…` : text;
}

// ── Human-readable field labels / value formatters for the diff modal ────────
const FIELD_LABELS = {
  // Inventory / Products
  item_name:              'Product',
  sku:                    'Product Code',
  quantity:               'Quantity',
  quantity_produced:      'Units Produced',
  quantity_received:      'Units Received',
  quantity_ordered:       'Units Ordered',
  quantity_consumed:      'Units Used',
  unit_cost:              'Unit Cost',
  total_cost:             'Total Cost',
  production_cost:        'Production Cost',
  reorder_level:          'Reorder Level',
  batch_number:           'Batch Number',
  expiry_date:            'Expiry Date',
  // Finance
  entry_type:             'Type',
  amount:                 'Amount',
  description:            'Description',
  expense_category:       'Category',
  // Sales
  customer:               'Customer',
  total_amount:           'Total Amount',
  fifo_batches_deducted:  'Batches Used (FIFO)',
  // Production
  batch_id:               'Batch ID',
  product_name:           'Product',
  product_sku:            'Product Code',
  status:                 'Status',
  finished_at:            'Completed At',
  assigned_to_name:       'Assigned To',
  deadline:               'Deadline',
  created_by_name:        'Created By',
  raw_materials_consumed: 'Raw Materials Used',
  // Supply Chain
  vendor_name:            'Supplier',
  po_id:                  'PO Number',
  inventory_restocked:    'Inventory Updated',
  finance_entry_created:  'Finance Recorded',
  is_auto_generated:      'Auto-Generated',
  auto_generated:         'Auto-Generated',
  target_table:           'Stock Table',
  // HR
  employee_id:            'Employee ID',
  full_name:              'Employee Name',
  department:             'Department',
  salary:                 'Salary',
  base_salary:            'Base Salary',
  joining_date:           'Join Date',
  is_active:              'Active',
  // Attendance / Leave
  date:                   'Date',
  start_date:             'From',
  end_date:               'To',
  reason:                 'Reason',
  is_paid_leave:          'Paid Leave',
  // Auth
  email:                  'Email',
  approved_by:            'Approved By',
  run_by:                 'Run By',
  // Generic
  created_at:             'Time',
};

const _money = (v) => (v != null ? `Rs. ${Number(v).toLocaleString()}` : null);

const VALUE_FORMATTERS = {
  amount:           _money,
  unit_cost:        _money,
  total_cost:       _money,
  total_amount:     _money,
  production_cost:  _money,
  salary:           _money,
  base_salary:      _money,
  auto_generated:        (v) => (v === true ? 'Yes — created automatically by system' : 'No — created manually'),
  is_auto_generated:     (v) => (v === true ? 'Yes — created automatically by system' : 'No — created manually'),
  inventory_restocked:   (v) => (v ? '✓ Inventory was updated' : '✗ Inventory not updated'),
  finance_entry_created: (v) => (v ? '✓ Finance record was created' : '✗ Finance record not created'),
  is_paid_leave:         (v) => (v ? 'Yes — paid leave' : 'No — unpaid leave'),
  is_active:             (v) => (v ? 'Active employee' : 'Deactivated'),
  entry_type: (v) => (v === 'REVENUE' ? '💰 Revenue (Money In)' : v === 'EXPENSE' ? '💸 Expense (Money Out)' : v),
  status: (v) => {
    const map = {
      DRAFT: '📝 Draft — awaiting approval',
      SENT: '📤 Sent to supplier',
      RECEIVED: '✅ Received',
      CANCELLED: '❌ Cancelled',
      PENDING: '⏳ Pending',
      ASSEMBLING: '🔧 In Assembly',
      QC: '🔍 Quality Check',
      FINISHED: '✅ Finished',
      Approved: '✅ Approved',
      Rejected: '❌ Rejected',
    };
    return map[v] || v;
  },
  raw_materials_consumed: (v) => {
    if (!Array.isArray(v) || v.length === 0) return 'None';
    return v.map((m) => `${m.quantity_consumed} units of ${m.sku}`).join(', ');
  },
  fifo_batches_deducted: (v) => (v != null ? `${v} stock batch${v !== 1 ? 'es' : ''}` : null),
};

function formatAuditState(state) {
  if (!state) return [];
  const rows = [];
  for (const [key, value] of Object.entries(state)) {
    // Hide null/undefined/empty values — no "Supplier: none" for a null vendor.
    if (value === null || value === undefined || value === '') continue;
    // Hide internal/technical keys the user doesn't need.
    if (['_error', 'source'].includes(key)) continue;
    const label = FIELD_LABELS[key] || key;
    const formatter = VALUE_FORMATTERS[key];
    const displayValue = formatter ? formatter(value) : String(value);
    if (displayValue === null || displayValue === undefined) continue;
    rows.push({ label, displayValue });
  }
  return rows;
}

// Action code → friendly modal title.
const ACTION_TITLES = {
  INVENTORY_ADD:           '📦 New Stock Added',
  INVENTORY_UPDATE:        '✏️ Stock Updated',
  INVENTORY_DEDUCT_FIFO:   '📉 Stock Deducted (Sale)',
  INVENTORY_DELETE:        '🗑️ Stock Removed',
  SALE_RECORDED:           '💰 Sale Recorded',
  FINANCE_ENTRY_CREATED:   '💵 Finance Entry Created',
  EMPLOYEE_CREATED:        '👤 Employee Added',
  EMPLOYEE_UPDATED:        '✏️ Employee Updated',
  EMPLOYEE_DEACTIVATED:    '🚫 Employee Deactivated',
  ATTENDANCE_MARKED:       '📋 Attendance Marked',
  LEAVE_REQUESTED:         '🏖️ Leave Requested',
  LEAVE_STATUS_CHANGED:    '✅ Leave Status Updated',
  PAYROLL_RUN:             '💸 Payroll Processed',
  BATCH_CREATED:           '🏭 Production Started',
  BATCH_STATUS_CHANGED:    '🔄 Production Status Updated',
  BATCH_FINISHED:          '✅ Production Completed',
  VENDOR_CREATED:          '🏢 Supplier Added',
  VENDOR_UPDATED:          '✏️ Supplier Updated',
  PO_CREATED:              '📋 Purchase Order Created',
  PO_STATUS_CHANGED:       '🔄 Purchase Order Updated',
  PO_RECEIVED:             '📦 Purchase Order Received',
  USER_APPROVED:           '✅ User Account Approved',
  USER_CREATED:            '👤 New Account Created',
};

function actionTitle(action = '') {
  return ACTION_TITLES[action] || action.replace(/_/g, ' ');
}

// Strip leftover technical phrasing from a server-built description string.
function cleanDescription(desc) {
  if (!desc) return '';
  return desc
    .replace('auto_generated=True', 'created automatically by system')
    .replace('auto_generated=False', 'created manually')
    .replace('auto_generated=true', 'created automatically by system')
    .replace('auto_generated=false', 'created manually')
    .replace(', low stock', ' — stock running low')
    .replace('DRAFT PO:', 'Purchase Order (Draft):')
    .replace('FIFO', 'stock batches')
    .replace('fifo', 'stock batches');
}

function AuditStatePanel({ state, label, labelColor }) {
  const rows = formatAuditState(state);
  return (
    <div style={{ flex: 1, minWidth: 0 }}>
      <div style={{
        fontSize: 11, fontWeight: 700, letterSpacing: 1,
        color: labelColor, marginBottom: 10, textTransform: 'uppercase',
      }}>
        {label}
      </div>
      {!state ? (
        <div style={{
          background: '#16162a', borderRadius: 8, padding: '14px 16px',
          color: '#888780', fontSize: 13, fontStyle: 'italic',
        }}>
          Nothing before — this was a new record
        </div>
      ) : rows.length === 0 ? (
        <div style={{
          background: '#16162a', borderRadius: 8, padding: '14px 16px',
          color: '#888780', fontSize: 13,
        }}>
          No details recorded
        </div>
      ) : (
        <div style={{ background: '#16162a', borderRadius: 8, overflow: 'hidden' }}>
          {rows.map(({ label: rowLabel, displayValue }, i) => (
            <div key={i} style={{
              display: 'flex', justifyContent: 'space-between',
              alignItems: 'flex-start', gap: 12, padding: '10px 16px',
              borderBottom: i < rows.length - 1 ? '0.5px solid rgba(255,255,255,0.06)' : 'none',
            }}>
              <span style={{ color: '#888780', fontSize: 12, flexShrink: 0, minWidth: 110 }}>
                {rowLabel}
              </span>
              <span style={{ color: '#e0dff5', fontSize: 13, textAlign: 'right', wordBreak: 'break-word' }}>
                {displayValue}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function AuditLogPage() {
  const user = useAuthStore((s) => s.user);
  const isAdmin = user?.role === 'Admin';

  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [module, setModule] = useState('');
  const [dateRange, setDateRange] = useState('this_week');
  const [search, setSearch] = useState('');
  const [diffRow, setDiffRow] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await getAuditLog({ module, dateRange, limit: 200 });
      if (res.success) setRows(Array.isArray(res.data) ? res.data : []);
      else toast.error(res.error || 'Failed to load audit log');
    } catch {
      toast.error('Network error while loading audit log');
    } finally {
      setLoading(false);
    }
  }, [module, dateRange]);

  useEffect(() => { load(); }, [load]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) =>
      (r.description || '').toLowerCase().includes(q) ||
      (r.action || '').toLowerCase().includes(q) ||
      (r.user_name || '').toLowerCase().includes(q)
    );
  }, [rows, search]);

  if (!isAdmin) {
    return (
      <div className="audit-page fade-in">
        <div className="audit-empty">You don’t have permission to view the audit log.</div>
      </div>
    );
  }

  return (
    <div className="audit-page fade-in">
      <div className="audit-header">
        <div>
          <h1 className="audit-title">
            <HiOutlineShieldCheck className="audit-title-icon" />
            Audit Log
          </h1>
          <p className="audit-subtitle">Complete record of all system changes</p>
        </div>
        <button className="audit-btn" onClick={load} title="Refresh">
          <HiOutlineArrowPath /> Refresh
        </button>
      </div>

      <div className="audit-filters">
        <select value={module} onChange={(e) => setModule(e.target.value)} className="audit-select">
          {MODULES.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
        </select>
        <select value={dateRange} onChange={(e) => setDateRange(e.target.value)} className="audit-select">
          {DATE_RANGES.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
        </select>
        <div className="audit-search">
          <HiOutlineMagnifyingGlass className="audit-search-icon" />
          <input
            type="text"
            placeholder="Search description, action, user…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
      </div>

      <div className="audit-table-card">
        <div className="audit-table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>User</th>
                <th>Action</th>
                <th>Module</th>
                <th>Description</th>
                <th style={{ textAlign: 'center' }}>State</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <Skeleton variant="table-row" count={8} />
              ) : filtered.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="audit-empty">No audit entries found for the selected filters.</div>
                  </td>
                </tr>
              ) : (
                filtered.map((r) => (
                  <tr key={r.id}>
                    <td className="audit-time">{fmtTime(r.created_at)}</td>
                    <td>{r.user_name || <span className="audit-system">System</span>}</td>
                    <td><span className={`audit-pill ${actionClass(r.action)}`}>{r.action}</span></td>
                    <td><span className="audit-module-pill">{r.module}</span></td>
                    <td className="audit-desc" title={r.description || ''}>{truncate(r.description)}</td>
                    <td style={{ textAlign: 'center' }}>
                      {(r.before_state || r.after_state) ? (
                        <button className="audit-diff-btn" onClick={() => setDiffRow(r)}>
                          <HiOutlineEye /> View diff
                        </button>
                      ) : (
                        <span className="audit-muted">—</span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {diffRow && (
        <Modal
          isOpen
          onClose={() => setDiffRow(null)}
          title={`${diffRow.action} — ${fmtTime(diffRow.created_at)}`}
          size="lg"
        >
          <div className="audit-diff">
            <div className="audit-diff-meta">{diffRow.description}</div>
            <div className="audit-diff-cols">
              <div className="audit-diff-col">
                <div className="audit-diff-label audit-diff-before">Before</div>
                <pre className="audit-json">
                  {diffRow.before_state ? JSON.stringify(diffRow.before_state, null, 2) : '(none)'}
                </pre>
              </div>
              <div className="audit-diff-col">
                <div className="audit-diff-label audit-diff-after">After</div>
                <pre className="audit-json">
                  {diffRow.after_state ? JSON.stringify(diffRow.after_state, null, 2) : '(none)'}
                </pre>
              </div>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
