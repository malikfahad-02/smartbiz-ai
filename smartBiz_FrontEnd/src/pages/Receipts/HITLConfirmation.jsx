import { useState } from 'react';
import { motion } from 'framer-motion';
import { HiOutlineCheck, HiOutlineTrash, HiOutlinePlus, HiOutlinePencilSquare } from 'react-icons/hi2';
import usePipelineStore from '@/stores/pipelineStore';
import Button from '@/components/UI/Button';
import Badge from '@/components/UI/Badge';
import './HITLConfirmation.css';

// ─── Batch Inventory Panel (new OCR format) ───────────────────────────────────
function BatchInventoryPanel({ payload, onChange }) {
  const [txType, setTxType] = useState(payload.transaction_type || 'add');
  const [items, setItems] = useState(
    () => (Array.isArray(payload.data) ? payload.data : []).map((i) => ({ ...i }))
  );

  const updateItem = (idx, key, val) => {
    const next = items.map((item, i) => (i === idx ? { ...item, [key]: val } : item));
    setItems(next);
    onChange({ ...payload, transaction_type: txType, data: next });
  };

  const handleTxType = (val) => {
    setTxType(val);
    onChange({ ...payload, transaction_type: val, data: items });
  };

  const addRow = () => {
    const next = [...items, { item_name: '', quantity: 0, unit_cost: 0.0, batch_number: null, expiry_date: null }];
    setItems(next);
    onChange({ ...payload, transaction_type: txType, data: next });
  };

  const removeRow = (idx) => {
    const next = items.filter((_, i) => i !== idx);
    setItems(next);
    onChange({ ...payload, transaction_type: txType, data: next });
  };

  return (
    <div className="hitl-action-card card-static">
      <div className="hitl-action-header">
        <div className="hitl-action-badges">
          <Badge variant="blue">batch_inventory</Badge>
          <Badge variant="gray">OCR Receipt</Badge>
        </div>
        <span className="hitl-action-label">{items.length} item(s) extracted</span>
      </div>

      {/* Transaction toggle */}
      <div style={{ marginBottom: '18px' }}>
        <label className="input-label" style={{ display: 'block', marginBottom: '6px' }}>
          Transaction Type
        </label>
        <select
          value={txType}
          onChange={(e) => handleTxType(e.target.value)}
          style={{
            width: '100%',
            padding: '9px 12px',
            border: '1px solid #d1d5db',
            borderRadius: '8px',
            fontSize: '0.93rem',
            fontWeight: 600,
            background: txType === 'add' ? '#f0fdf4' : '#fff7ed',
            color: txType === 'add' ? '#15803d' : '#c2410c',
            cursor: 'pointer',
          }}
        >
          <option value="add">➕ Add Items to Inventory (Purchase / Inbound)</option>
          <option value="deduct">➖ Remove Items from Inventory (Sale / Outbound)</option>
        </select>
      </div>

      {/* Item table */}
      <div className="table-container">
        <table className="hitl-table">
          <thead>
            <tr>
              <th>Item Name</th>
              <th>Qty</th>
              <th>Unit Cost</th>
              {txType === 'add' && <th>Batch #</th>}
              {txType === 'add' && <th>Expiry Date</th>}
              <th></th>
            </tr>
          </thead>
          <tbody>
            {items.map((item, idx) => (
              <tr key={idx}>
                <td>
                  <input className="hitl-cell-input" type="text" value={item.item_name ?? ''} onChange={(e) => updateItem(idx, 'item_name', e.target.value)} />
                </td>
                <td>
                  <input className="hitl-cell-input" type="number" value={item.quantity ?? 0} onChange={(e) => updateItem(idx, 'quantity', parseFloat(e.target.value) || 0)} />
                </td>
                <td>
                  <input className="hitl-cell-input" type="number" value={item.unit_cost ?? 0} onChange={(e) => updateItem(idx, 'unit_cost', parseFloat(e.target.value) || 0)} />
                </td>
                {txType === 'add' && (
                  <td>
                    <input className="hitl-cell-input" type="text" placeholder="e.g. BATCH-001" value={item.batch_number ?? ''} onChange={(e) => updateItem(idx, 'batch_number', e.target.value || null)} />
                  </td>
                )}
                {txType === 'add' && (
                  <td>
                    <input className="hitl-cell-input" type="date" value={item.expiry_date ? String(item.expiry_date).slice(0, 10) : ''} onChange={(e) => updateItem(idx, 'expiry_date', e.target.value || null)} />
                  </td>
                )}
                <td>
                  <button className="hitl-row-delete" onClick={() => removeRow(idx)} title="Remove row">
                    <HiOutlineTrash />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <Button variant="ghost" size="sm" icon={HiOutlinePlus} onClick={addRow} style={{ marginTop: '8px' }}>
        Add Row
      </Button>
    </div>
  );
}

// ─── Main HITLConfirmation ────────────────────────────────────────────────────
export default function HITLConfirmation() {
  const { agentPayload, confirm, discard, updatePayload } = usePipelineStore();
  const [editablePayload, setEditablePayload] = useState(
    JSON.parse(JSON.stringify(agentPayload))
  );

  if (!editablePayload) return null;

  // Detect the new OCR batch format
  const isBatchOCR =
    !Array.isArray(editablePayload) &&
    editablePayload.target_table === 'batch_inventory' &&
    Array.isArray(editablePayload.data);

  const isMultiModule = !isBatchOCR && Array.isArray(editablePayload);
  const actions = isMultiModule ? editablePayload : [editablePayload];

  const handleFieldChange = (actionIdx, field, value) => {
    const updated = [...actions];
    updated[actionIdx] = {
      ...updated[actionIdx],
      data: { ...updated[actionIdx].data, [field]: value },
    };
    const newPayload = isMultiModule ? updated : updated[0];
    setEditablePayload(newPayload);
    updatePayload(newPayload);
  };

  const handleLineItemChange = (actionIdx, rowIdx, field, value) => {
    const updated = JSON.parse(JSON.stringify(actions));
    const row = updated[actionIdx].data.line_items[rowIdx];
    row[field] = value;
    if (field === 'quantity' || field === 'unit_cost') {
      const qty = Number(row.quantity) || 0;
      const cost = Number(row.unit_cost) || 0;
      row.item_total = Math.round(qty * cost * 100) / 100;
    }
    const newPayload = isMultiModule ? updated : updated[0];
    setEditablePayload(newPayload);
    updatePayload(newPayload);
  };

  const addLineItem = (actionIdx) => {
    const updated = JSON.parse(JSON.stringify(actions));
    updated[actionIdx].data.line_items.push({
      item_name: '',
      sku: '',
      quantity: 0,
      unit_cost: 0,
      reorder_level: 0,
    });
    const newPayload = isMultiModule ? updated : updated[0];
    setEditablePayload(newPayload);
    updatePayload(newPayload);
  };

  const removeLineItem = (actionIdx, rowIdx) => {
    const updated = JSON.parse(JSON.stringify(actions));
    updated[actionIdx].data.line_items.splice(rowIdx, 1);
    const newPayload = isMultiModule ? updated : updated[0];
    setEditablePayload(newPayload);
    updatePayload(newPayload);
  };

  const getTableBadgeVariant = (table) => {
    if (table.includes('inventory')) return 'blue';
    if (table.includes('sale')) return 'green';
    if (table.includes('finance')) return 'purple';
    if (table.includes('hr')) return 'amber';
    return 'gray';
  };

  return (
    <motion.div
      className="hitl-container fade-in"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div className="hitl-header">
        <div>
          <h2 className="hitl-title">
            <HiOutlinePencilSquare /> Review & Confirm
          </h2>
          <p className="hitl-subtitle">
            Review the AI-generated data below. Edit any fields before confirming.
          </p>
        </div>
      </div>

      <div className="hitl-actions-list">
        {/* ── New OCR batch format ── */}
        {isBatchOCR ? (
          <BatchInventoryPanel
            payload={editablePayload}
            onChange={(updated) => {
              setEditablePayload(updated);
              updatePayload(updated);
            }}
          />
        ) : (
          /* ── Legacy multi-module / flat format ── */
          actions.map((action, actionIdx) => (
            <div key={actionIdx} className="hitl-action-card card-static">
              <div className="hitl-action-header">
                <div className="hitl-action-badges">
                  <Badge variant={getTableBadgeVariant(action.target_table)}>
                    {action.target_table}
                  </Badge>
                  <Badge variant="gray">{action.action}</Badge>
                </div>
                <span className="hitl-action-label">
                  Module {actionIdx + 1} of {actions.length}
                </span>
              </div>

              {action.data.line_items ? (
                <div className="hitl-table-section">
                  <div className="table-container">
                    <table className="hitl-table">
                      <thead>
                        <tr>
                          {Object.keys(action.data.line_items[0] || {}).map((key) => (
                            <th key={key}>{key.replace(/_/g, ' ')}</th>
                          ))}
                          <th>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {action.data.line_items.map((item, rowIdx) => (
                          <tr key={rowIdx}>
                            {Object.entries(item).map(([key, val]) => (
                              <td key={key}>
                                <input
                                  className="hitl-cell-input"
                                  type={key.toLowerCase().includes('date') ? 'date' : typeof val === 'number' ? 'number' : 'text'}
                                  value={key.toLowerCase().includes('date') ? (val ? String(val).slice(0, 10) : '') : (val ?? '')}
                                  onChange={(e) =>
                                    handleLineItemChange(
                                      actionIdx,
                                      rowIdx,
                                      key,
                                      typeof val === 'number' ? Number(e.target.value) : e.target.value
                                    )
                                  }
                                />
                              </td>
                            ))}
                            <td>
                              <button
                                className="hitl-row-delete"
                                onClick={() => removeLineItem(actionIdx, rowIdx)}
                                title="Remove row"
                              >
                                <HiOutlineTrash />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <Button variant="ghost" size="sm" icon={HiOutlinePlus} onClick={() => addLineItem(actionIdx)}>
                    Add Row
                  </Button>
                </div>
              ) : (
                <div className="hitl-fields">
                  {Object.entries(action.data).map(([key, val]) => (
                    <div key={key} className="hitl-field">
                      <label className="input-label">{key.replace(/_/g, ' ')}</label>
                      {key.includes('date') ? (
                        <input
                          type="date"
                          className="input"
                          value={val ? String(val).slice(0, 10) : ''}
                          onChange={(e) => handleFieldChange(actionIdx, key, e.target.value)}
                        />
                      ) : (
                        <input
                          type={typeof val === 'number' ? 'number' : 'text'}
                          className="input"
                          value={val ?? ''}
                          onChange={(e) =>
                            handleFieldChange(
                              actionIdx,
                              key,
                              typeof val === 'number' ? Number(e.target.value) : e.target.value
                            )
                          }
                        />
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>

      {/* Confirm / Discard */}
      <div className="hitl-buttons">
        <Button variant="success" size="lg" icon={HiOutlineCheck} onClick={confirm}>
          Confirm & Save
        </Button>
        <Button variant="danger" size="lg" icon={HiOutlineTrash} onClick={discard}>
          Discard
        </Button>
      </div>
    </motion.div>
  );
}
