import { useState, useEffect, useMemo } from 'react';
import { useParams, useLocation } from 'react-router-dom';
import toast from 'react-hot-toast';
import { HiOutlineMagnifyingGlass, HiOutlineChevronUp, HiOutlineChevronDown, HiOutlineChevronLeft, HiOutlineChevronRight, HiOutlinePlus, HiOutlinePencilSquare, HiOutlineTrash } from 'react-icons/hi2';
import useDataStore from '@/stores/dataStore';
import Badge from '@/components/UI/Badge';
import Skeleton from '@/components/UI/Skeleton';
import Modal from '@/components/UI/Modal';
import { createCustomer, updateCustomer, deleteCustomer } from '@/services/api';
import './ModulePage.css';

const moduleConfigs = {
  inventory: {
    title: 'Inventory',
    key: 'inventory',
    columns: [
      { key: 'item_id', label: 'ID', width: '60px' },
      { key: 'item_name', label: 'Item Name' },
      { key: 'sku', label: 'SKU', mono: true },
      { key: 'batch_number', label: 'Batch No.', render: (row) => (
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: row.batch_number ? 'var(--text-secondary)' : 'var(--text-muted)' }}>
          {row.batch_number || 'N/A'}
        </span>
      )},
      { key: 'expiry_date', label: 'Expiry Date', render: (row) => {
        if (!row.expiry_date) return <span style={{ color: 'var(--text-muted)' }}>—</span>;
        const d = new Date(row.expiry_date);
        const now = new Date();
        const daysLeft = Math.ceil((d - now) / 86_400_000);
        const label = d.toLocaleDateString('en-US', { month: '2-digit', day: '2-digit', year: 'numeric' });
        if (daysLeft < 0)  return <span style={{ color: '#ef4444', fontWeight: 600 }}>{label} (Expired)</span>;
        if (daysLeft <= 30) return <span style={{ color: '#f59e0b', fontWeight: 600 }}>{label} ({daysLeft}d)</span>;
        return <span>{label}</span>;
      }},
      { key: 'quantity', label: 'Qty', align: 'right', render: (row) => (
        <span style={row.quantity <= row.reorder_level
          ? { color: '#ef4444', fontWeight: 700 }
          : undefined
        }>
          {row.quantity}
          <span style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginLeft: 4 }}>{row.unit_of_measure || 'pcs'}</span>
          {row.quantity <= row.reorder_level && ' ⚠'}
        </span>
      )},
      { key: 'unit_cost', label: 'Unit Cost', align: 'right', format: 'currency' },
      { key: 'reorder_level', label: 'Reorder Lvl', align: 'right' },
      { key: '_status', label: 'Status', render: (row) => {
        if (row.quantity <= row.reorder_level) return <Badge variant="red" dot>Low Stock</Badge>;
        if (row.quantity <= row.reorder_level * 2) return <Badge variant="amber" dot>Warning</Badge>;
        return <Badge variant="green" dot>In Stock</Badge>;
      }},
    ],
  },
  sales: {
    title: 'Sales',
    key: 'sales',
    columns: [
      { key: 'sale_id', label: 'ID', width: '60px' },
      { key: 'item_name', label: 'Item' },
      { key: 'customer_name', label: 'Customer' },
      { key: 'quantity_sold', label: 'Qty', align: 'right', render: (row) => (
        <span>
          {row.quantity_sold}
          <span style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginLeft: 4 }}>{row.unit_of_measure || 'pcs'}</span>
        </span>
      )},
      { key: 'sale_price', label: 'Sale Price', align: 'right', format: 'currency' },
      { key: 'sale_date', label: 'Date', format: 'date' },
      { key: 'sale_date', label: 'Time', format: 'time' },
    ],
  },
  finance: {
    title: 'Finance',
    key: 'finance',
    columns: [
      { key: 'entry_id', label: 'ID', width: '60px' },
      { key: 'entry_type', label: 'Type', render: (row) => (
        <Badge variant={row.entry_type === 'INCOME' ? 'green' : 'red'}>
          {row.entry_type}
        </Badge>
      )},
      { key: 'amount', label: 'Amount', align: 'right', format: 'currency' },
      { key: 'description', label: 'Description' },
      { key: 'entry_date', label: 'Date', format: 'date' },
      { key: 'entry_date', label: 'Time', format: 'time' },
    ],
  },
  hr: {
    title: 'Human Resources',
    key: 'hr',
    columns: [
      { key: 'employee_id', label: 'ID', width: '60px' },
      { key: 'full_name', label: 'Full Name' },
      { key: 'department', label: 'Department' },
      { key: 'salary', label: 'Salary', align: 'right', format: 'currency' },
      { key: 'joining_date', label: 'Joined', format: 'date' },
      { key: 'joining_date', label: 'Time', format: 'time' },
      { key: 'is_active', label: 'Status', render: (row) => {
        if (row.is_active !== false) {
          return (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', padding: '2px 10px', fontSize: '0.73rem', fontWeight: 700, color: '#166534', background: '#dcfce7', borderRadius: '9999px', border: '1px solid #bbf7d0' }}>
              <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#22c55e', flexShrink: 0 }} />
              Active
            </span>
          );
        }
        return (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', padding: '2px 10px', fontSize: '0.73rem', fontWeight: 700, color: '#374151', background: '#f3f4f6', borderRadius: '9999px', border: '1px solid #e5e7eb' }}>
            <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#9ca3af', flexShrink: 0 }} />
            On Leave
          </span>
        );
      }},
    ],
  },
  customers: {
    title: 'Customers',
    key: 'customers',
    crud: true,   // enables the Add/Edit/Delete customer UI in this module
    columns: [
      { key: 'id', label: 'ID', width: '60px' },
      { key: 'full_name', label: 'Full Name' },
      { key: 'email', label: 'Email' },
      { key: 'phone', label: 'Phone' },
      { key: 'company_name', label: 'Company' },
      { key: 'address', label: 'Address' },
      { key: 'created_at', label: 'Created', format: 'date' },
    ],
  },
};

const EMPTY_CUSTOMER = { full_name: '', email: '', phone: '', address: '', company_name: '', notes: '' };

const PAGE_SIZE = 10;

export default function ModulePage() {
  const location = useLocation();
  const moduleName = location.pathname.replace('/', '');
  const config = moduleConfigs[moduleName];

  const data = useDataStore((s) => s[config?.key] || []);
  const loading = useDataStore((s) => s.loading[config?.key]);
  const fetchModule = useDataStore((s) => s.fetchModule);

  const [search, setSearch] = useState('');
  const [sortKey, setSortKey] = useState(null);
  const [sortDir, setSortDir] = useState('asc');
  const [page, setPage] = useState(1);

  // Customer CRUD (only used when config.crud is set)
  const [showCustomerModal, setShowCustomerModal] = useState(false);
  const [editingCustomer, setEditingCustomer] = useState(null);

  useEffect(() => {
    if (config) fetchModule(config.key);
  }, [config?.key]);

  const openNewCustomer = () => { setEditingCustomer(null); setShowCustomerModal(true); };
  const openEditCustomer = (row) => { setEditingCustomer(row); setShowCustomerModal(true); };

  const handleDeleteCustomer = async (row) => {
    if (!window.confirm(`Delete customer "${row.full_name}"? This cannot be undone.`)) return;
    const res = await deleteCustomer(row.id);
    if (res.success) { toast.success(`"${row.full_name}" deleted`); fetchModule('customers'); }
    else toast.error(res.error || 'Failed to delete customer');
  };

  const filtered = useMemo(() => {
    let rows = [...data];

    if (search) {
      const s = search.toLowerCase();
      rows = rows.filter((row) =>
        Object.values(row).some((v) => String(v).toLowerCase().includes(s))
      );
    }

    if (sortKey) {
      rows.sort((a, b) => {
        const va = a[sortKey];
        const vb = b[sortKey];
        if (typeof va === 'number') return sortDir === 'asc' ? va - vb : vb - va;
        return sortDir === 'asc'
          ? String(va).localeCompare(String(vb))
          : String(vb).localeCompare(String(va));
      });
    }

    return rows;
  }, [data, search, sortKey, sortDir]);

  const totalPages = Math.ceil(filtered.length / PAGE_SIZE);
  const pageData = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const handleSort = (key) => {
    if (key.startsWith('_')) return;
    if (sortKey === key) {
      setSortDir(sortDir === 'asc' ? 'desc' : 'asc');
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
  };

  const formatValue = (value, format) => {
    if (format === 'currency' && typeof value === 'number') {
      return `Rp ${value.toLocaleString()}`;
    }
    if (format === 'date' && value) {
      const d = new Date(value);
      if (!isNaN(d)) {
        const day = String(d.getDate()).padStart(2, '0');
        const month = String(d.getMonth() + 1).padStart(2, '0');
        const year = d.getFullYear();
        return `${day}-${month}-${year}`;
      }
    }
    if (format === 'time' && value) {
      const d = new Date(value);
      if (!isNaN(d)) {
        return d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', hour12: true });
      }
    }
    return value;
  };

  if (!config) return <div className="module-error">Module not found</div>;

  return (
    <div className="module-page fade-in">
      {/* Toolbar */}
      <div className="module-toolbar">
        <div className="module-search-wrap">
          <HiOutlineMagnifyingGlass className="module-search-icon" />
          <input
            type="text"
            className="input module-search"
            placeholder={`Search ${config.title.toLowerCase()}...`}
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
          />
        </div>
        <span className="module-count">{filtered.length} records</span>
        {config.crud && (
          <button className="module-btn module-btn-primary module-add-btn" onClick={openNewCustomer}>
            <HiOutlinePlus /> Add Customer
          </button>
        )}
      </div>

      {/* Table */}
      <div className="module-table-card card-static">
        <div className="table-container">
          <table>
            <thead>
              <tr>
                {config.columns.map((col) => (
                  <th
                    key={col.key}
                    style={{ width: col.width, textAlign: col.align || 'left' }}
                    onClick={() => handleSort(col.key)}
                  >
                    <span className="th-content">
                      {col.label}
                      {sortKey === col.key && (
                        sortDir === 'asc'
                          ? <HiOutlineChevronUp className="sort-icon" />
                          : <HiOutlineChevronDown className="sort-icon" />
                      )}
                    </span>
                  </th>
                ))}
                {config.crud && <th style={{ textAlign: 'center', width: '110px' }}>Actions</th>}
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <Skeleton variant="table-row" count={5} />
              ) : pageData.length === 0 ? (
                <tr>
                  <td colSpan={config.columns.length + (config.crud ? 1 : 0)} className="empty-cell">
                    <div className="empty-state">
                      <span className="empty-icon">📭</span>
                      <p>No records found</p>
                    </div>
                  </td>
                </tr>
              ) : (
                pageData.map((row, rowIdx) => (
                  <tr key={rowIdx}>
                    {config.columns.map((col) => (
                      <td
                        key={col.key}
                        style={{ textAlign: col.align || 'left' }}
                        className={col.mono ? 'mono-cell' : ''}
                      >
                        {col.render
                          ? col.render(row)
                          : formatValue(row[col.key], col.format)}
                      </td>
                    ))}
                    {config.crud && (
                      <td style={{ textAlign: 'center' }}>
                        <div className="module-row-actions">
                          <button className="icon-btn" title="Edit" onClick={() => openEditCustomer(row)}>
                            <HiOutlinePencilSquare />
                          </button>
                          <button className="icon-btn icon-btn-danger" title="Delete" onClick={() => handleDeleteCustomer(row)}>
                            <HiOutlineTrash />
                          </button>
                        </div>
                      </td>
                    )}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="module-pagination">
            <button
              className="pagination-btn"
              onClick={() => setPage(Math.max(1, page - 1))}
              disabled={page === 1}
            >
              <HiOutlineChevronLeft />
            </button>
            <span className="pagination-info">
              Page {page} of {totalPages}
            </span>
            <button
              className="pagination-btn"
              onClick={() => setPage(Math.min(totalPages, page + 1))}
              disabled={page === totalPages}
            >
              <HiOutlineChevronRight />
            </button>
          </div>
        )}
      </div>

      {config.crud && showCustomerModal && (
        <CustomerModal
          customer={editingCustomer}
          onClose={() => { setShowCustomerModal(false); setEditingCustomer(null); }}
          onSaved={() => { setShowCustomerModal(false); setEditingCustomer(null); fetchModule('customers'); }}
        />
      )}
    </div>
  );
}

// ===========================================================================
// Customer create / edit modal
// ===========================================================================
function CustomerModal({ customer, onClose, onSaved }) {
  const isEdit = !!customer;
  const [form, setForm] = useState(
    isEdit
      ? {
          full_name: customer.full_name || '',
          email: customer.email || '',
          phone: customer.phone || '',
          address: customer.address || '',
          company_name: customer.company_name || '',
          notes: customer.notes || '',
        }
      : { ...EMPTY_CUSTOMER }
  );
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setForm((p) => ({ ...p, [k]: v }));

  const submit = async (e) => {
    e.preventDefault();
    if (!form.full_name.trim()) { toast.error('Customer name is required'); return; }
    setBusy(true);
    try {
      const payload = {
        full_name: form.full_name.trim(),
        email: form.email.trim() || null,
        phone: form.phone.trim() || null,
        address: form.address.trim() || null,
        company_name: form.company_name.trim() || null,
        notes: form.notes.trim() || null,
      };
      const res = isEdit
        ? await updateCustomer(customer.id, payload)
        : await createCustomer(payload);
      if (res.success) { toast.success(isEdit ? 'Customer updated' : 'Customer added'); onSaved(); }
      else toast.error(res.error || 'Failed to save customer');
    } finally {
      setBusy(false);
    }
  };

  const footer = (
    <>
      <button className="module-btn module-btn-ghost" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="module-btn module-btn-primary" onClick={submit} disabled={busy} form="customer-form">
        {busy ? 'Saving…' : (isEdit ? 'Save' : 'Add Customer')}
      </button>
    </>
  );

  return (
    <Modal isOpen onClose={onClose} title={isEdit ? `Edit — ${customer.full_name}` : 'Add Customer'} footer={footer} size="md">
      <form id="customer-form" className="module-form" onSubmit={submit}>
        <label className="module-field">
          <span>Full Name *</span>
          <input value={form.full_name} onChange={(e) => set('full_name', e.target.value)} placeholder="e.g. Ali Khan" required />
        </label>
        <div className="module-field-row">
          <label className="module-field">
            <span>Email</span>
            <input type="email" value={form.email} onChange={(e) => set('email', e.target.value)} placeholder="optional" />
          </label>
          <label className="module-field">
            <span>Phone</span>
            <input value={form.phone} onChange={(e) => set('phone', e.target.value)} placeholder="optional" />
          </label>
        </div>
        <div className="module-field-row">
          <label className="module-field">
            <span>Company</span>
            <input value={form.company_name} onChange={(e) => set('company_name', e.target.value)} placeholder="optional" />
          </label>
          <label className="module-field">
            <span>Address</span>
            <input value={form.address} onChange={(e) => set('address', e.target.value)} placeholder="optional" />
          </label>
        </div>
        <label className="module-field">
          <span>Notes</span>
          <textarea rows={2} value={form.notes} onChange={(e) => set('notes', e.target.value)} placeholder="optional" />
        </label>
      </form>
    </Modal>
  );
}
