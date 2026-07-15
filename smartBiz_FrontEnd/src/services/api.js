// ============================================
// SmartBiz AI - API Service Layer (Production)
// ============================================
// Connects to FastAPI backend at localhost:8000.
// All functions return { success: bool, data: object }.

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

/**
 * Read the JWT from localStorage. Read directly (not via the Zustand store)
 * to avoid a circular import between api.js and authStore.js.
 */
export function getToken() {
  try {
    return localStorage.getItem('smartbiz_token');
  } catch {
    return null;
  }
}

/**
 * Build request headers with the Authorization bearer token attached.
 * Use this in any direct fetch() call that hits a protected endpoint.
 */
export function authHeaders(extra = {}) {
  const token = getToken();
  return {
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...extra,
  };
}

/**
 * Clear the session and bounce to /login. Called on any 401 response.
 */
export function handleUnauthorized() {
  try {
    localStorage.removeItem('smartbiz_user');
    localStorage.removeItem('smartbiz_token');
  } catch {
    /* ignore */
  }
  if (typeof window !== 'undefined' && window.location.pathname !== '/login') {
    window.location.href = '/login';
  }
}

/**
 * Fetch the canonical unit-of-measure list (public endpoint, no auth).
 * Returns the raw { units, labels, groups, default } object so UnitSelect can
 * consume it directly. Callers should catch/fallback on failure.
 */
export const fetchUnits = () =>
  fetch(`${API_BASE}/api/units`).then((r) => r.json());

/**
 * Generic fetch wrapper with error handling + auth.
 */
async function request(url, options = {}) {
  try {
    const isFormData = options.body instanceof FormData;
    const res = await fetch(`${API_BASE}${url}`, {
      ...options,
      headers: {
        ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
        ...authHeaders(),
        ...options.headers,
      },
    });

    if (res.status === 401) {
      handleUnauthorized();
      return { success: false, error: 'Session expired. Please log in again.' };
    }

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      return {
        success: false,
        error: errBody.detail || `Request failed (${res.status})`,
      };
    }

    return await res.json();
  } catch (err) {
    return {
      success: false,
      error: err.message || 'Network error - is the backend running?',
    };
  }
}

/**
 * POST /api/upload-receipt
 * Full pipeline: OCR -> Agent -> pending action.
 * @param {File} file - Receipt image file
 * @param {string} command - Optional user command
 * @returns {Promise<{success, data: {ocr_result, pending_action}}>}
 */
export async function uploadReceipt(file, command = '') {
  const formData = new FormData();
  formData.append('file', file);
  if (command) formData.append('command', command);

  return request('/api/upload-receipt', {
    method: 'POST',
    body: formData,
  });
}

/**
 * POST /api/chat
 * @param {string} message
 * @param {Array} history - Last N messages [{role, content}]
 * @returns {Promise<{success, data: {intent, response, payload?, target_table?}}>}
 */
export async function sendChat(message, history = []) {
  return request('/api/chat', {
    method: 'POST',
    body: JSON.stringify({ message, history }),
  });
}

/**
 * POST /api/chat/feedback
 * Record a thumbs-down flag on an AI response.
 * @param {object} feedbackData - { message_id, session_id, user_query, ai_response,
 *   intent_detected, target_table, feedback_type, user_comment }
 */
export async function submitChatFeedback(feedbackData) {
  return request('/api/chat/feedback', {
    method: 'POST',
    body: JSON.stringify(feedbackData),
  });
}

/**
 * GET /api/chat/feedback/stats (Admin)
 * @param {number} days - look-back window
 */
export async function getFeedbackStats(days = 30) {
  return request(`/api/chat/feedback/stats?days=${days}`);
}

// ─── Track D: Executive Reporting ────────────────────────────────────────────
/** GET /api/executive/kpis?range= — cross-module KPI bundle. */
export async function fetchExecutiveKPIs(range = 'week') {
  return request(`/api/executive/kpis?range=${range}`);
}

/** GET /api/executive/summary?range= — cached AI summary (regenerates if stale). */
export async function fetchExecutiveSummary(range = 'week') {
  return request(`/api/executive/summary?range=${range}`);
}

/** POST /api/executive/summary/regenerate?range= — force a fresh summary (Admin). */
export async function regenerateExecutiveSummary(range = 'week') {
  return request(`/api/executive/summary/regenerate?range=${range}`, { method: 'POST' });
}

/** GET /api/executive/kpis/trend?range= — per-day labor-efficiency series. */
export async function fetchLaborEfficiencyTrend(range = 'week') {
  return request(`/api/executive/kpis/trend?range=${range}`);
}

/**
 * POST /api/execute-action
 * Execute confirmed HITL payload.
 * @param {object|Array} payload
 * @returns {Promise<{success, data: {ok, message}}>}
 */
export async function confirmAction(payload) {
  return request('/api/execute-action', {
    method: 'POST',
    body: JSON.stringify({ payload }),
  });
}

/**
 * GET /api/data/{table}
 * @param {string} table - Table name
 * @param {object} filters - { search: "term" }
 * @returns {Promise<{success, data: Array}>}
 */
export async function getData(table, filters = {}) {
  const params = new URLSearchParams(filters);
  return request(`/api/data/${table}?${params}`);
}

/**
 * POST /api/auth/login
 */
export async function loginUser(email, password) {
  return request('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ email, password }),
  });
}


/**
 * GET /api/dashboard-stats
 * Aggregated dashboard data from live DB.
 */
export async function getDashboardStats() {
  return request('/api/dashboard-stats');
}

/**
 * POST /api/signup
 */
export async function signupUser(data) {
  return request('/api/signup', {
    method: 'POST',
    body: JSON.stringify(data),
  });
}

/**
 * GET /api/chat/history/{sessionId}
 * Retrieve persistent chat history (last 48 hours).
 * @param {string} sessionId
 * @returns {Promise<{session_id, messages: Array}>}
 */
export async function getChatHistory(sessionId = 'default_user') {
  return request(`/api/chat/history/${sessionId}`);
}

/**
 * GET /api/hr/employee/{id}
 * Fetch a single employee record by ID.
 */
export async function getEmployeeById(employeeId) {
  return request(`/api/hr/employee/${employeeId}`);
}

/**
 * PATCH /api/hr/employee/{id}
 * Update specific fields of an employee record.
 */
export async function updateEmployeeById(employeeId, updates) {
  return request(`/api/hr/employee/${employeeId}`, {
    method: 'PATCH',
    body: JSON.stringify(updates),
  });
}

/**
 * GET /api/alerts/low-stock
 * Fetch proactive low-stock alert strings.
 * @returns {Promise<{alerts: string[]}>}
 */
export async function getLowStockAlerts() {
  return request('/api/alerts/low-stock');
}

/**
 * GET /api/hr/attendance?date=YYYY-MM-DD
 * Fetch attendance records for a given date with employee names.
 * @param {string} dateStr - Date in YYYY-MM-DD format (defaults to today)
 */
export async function getAttendance(dateStr = '') {
  const params = dateStr ? `?date=${dateStr}` : '';
  return request(`/api/hr/attendance${params}`, {
    // Force a fresh fetch every time — never serve a browser-cached employee list
    cache: 'no-store',
  });
}

/**
 * POST /api/hr/attendance/mark
 * Bulk mark attendance for employees on a given date.
 * @param {string} dateStr - Date in YYYY-MM-DD format
 * @param {Array} records - [{employee_id: int, status: string}]
 */
export async function markAttendance(dateStr, records) {
  return request('/api/hr/attendance/mark', {
    method: 'POST',
    body: JSON.stringify({ date: dateStr, records }),
  });
}

// ============================================
// Production & Manufacturing
// ============================================
// The /api/production/* endpoints return their payload RAW (a list or a plain
// dict), not wrapped in { success, data }. normalizeRaw() re-wraps a successful
// raw response into the { success, data } shape the rest of the UI expects,
// while leaving the wrapper's own error objects ({ success: false, error })
// untouched.
function normalizeRaw(res) {
  if (res && res.success === false) return res; // request() already flagged an error
  return { success: true, data: res };
}

// ============================================
// Raw Materials (separate table from inventory_items)
// ============================================

/**
 * GET /api/data/raw_materials
 * @param {object} filters - { search: "term" }
 * @returns {Promise<{success, data: Array}>}
 */
export async function fetchRawMaterials(filters = {}) {
  const params = new URLSearchParams(filters);
  return request(`/api/data/raw_materials?${params}`);
}

/**
 * POST /api/execute-action — create a raw material (INSERT into raw_materials).
 * @param {object} data - { item_name, sku?, quantity?, unit_cost?, reorder_level?,
 *                          supplier?, lead_time_days?, material_grade?, ... }
 */
export async function createRawMaterial(data) {
  return request('/api/execute-action', {
    method: 'POST',
    body: JSON.stringify({
      payload: { action: 'INSERT', target_table: 'raw_materials', data },
    }),
  });
}

/**
 * GET /api/raw-materials/alerts — low-stock + expiry alerts for raw materials.
 */
export async function getRawMaterialAlerts() {
  return request('/api/raw-materials/alerts');
}

/**
 * GET /api/production/kpis
 * @returns {Promise<{success, data: {active_batches, finished_today, units_produced_week, overdue_batches}}>}
 */
export async function getProductionKpis() {
  return normalizeRaw(await request('/api/production/kpis'));
}

/**
 * GET /api/production/batches?status=
 * @param {string} status - Optional status filter (PENDING|ASSEMBLING|QC|FINISHED)
 * @returns {Promise<{success, data: Array}>}
 */
export async function getProductionBatches(status = '') {
  const q = status ? `?status=${encodeURIComponent(status)}` : '';
  return normalizeRaw(await request(`/api/production/batches${q}`));
}

/**
 * POST /api/production/batches
 * @param {object} payload - { product_sku, quantity_to_produce, assigned_to_id?, deadline?, notes? }
 */
export async function createProductionBatch(payload) {
  return normalizeRaw(await request('/api/production/batches', {
    method: 'POST',
    body: JSON.stringify(payload),
  }));
}

/**
 * PATCH /api/production/batches/{id}/status  (admin only)
 * @param {number} batchId
 * @param {string} status - ASSEMBLING|QC|FINISHED
 */
export async function updateBatchStatus(batchId, status) {
  return normalizeRaw(await request(`/api/production/batches/${batchId}/status`, {
    method: 'PATCH',
    body: JSON.stringify({ status }),
  }));
}

/**
 * GET /api/production/bom
 * @returns {Promise<{success, data: object}>} grouped by finished_product_sku
 */
export async function getBomItems() {
  return normalizeRaw(await request('/api/production/bom'));
}

/**
 * POST /api/production/bom  (admin only)
 * @param {object} payload - { finished_product_sku, raw_material_sku, quantity_per_unit }
 */
export async function createBomItem(payload) {
  return normalizeRaw(await request('/api/production/bom', {
    method: 'POST',
    body: JSON.stringify(payload),
  }));
}

/**
 * DELETE /api/production/bom/{id}  (admin only)
 * @param {number} bomId
 */
export async function deleteBomItem(bomId) {
  return normalizeRaw(await request(`/api/production/bom/${bomId}`, {
    method: 'DELETE',
  }));
}

// ============================================
// Product costing + profit (Track K)
// ============================================

/** GET /api/production/cost-config/universal — the global default cost config (single row). */
export async function getUniversalCostConfig() {
  return normalizeRaw(await request('/api/production/cost-config/universal'));
}

/** PUT /api/production/cost-config/universal  (admin only) — update the global defaults.
 * @param {object} payload - { direct_labor_per_unit?, moh_per_unit?, sga_per_unit?,
 *                             logistics_per_unit?, target_margin_pct? }
 */
export async function updateUniversalCostConfig(payload) {
  return normalizeRaw(await request('/api/production/cost-config/universal', {
    method: 'PUT',
    body: JSON.stringify(payload),
  }));
}

/** GET /api/production/cost-config/{sku} — returns the config (creates a default if missing). */
export async function getCostConfig(productSku) {
  return normalizeRaw(await request(`/api/production/cost-config/${encodeURIComponent(productSku)}`));
}

/**
 * POST /api/production/cost-config  (admin only) — create/update a product's cost config.
 * @param {object} payload - { product_sku, product_name?, direct_labor_per_unit?, moh_per_unit?,
 *                             sga_per_unit?, logistics_per_unit?, target_margin_pct?, fixed_selling_price? }
 */
export async function upsertCostConfig(payload) {
  return normalizeRaw(await request('/api/production/cost-config', {
    method: 'POST',
    body: JSON.stringify(payload),
  }));
}

/** GET /api/production/batch/{id}/cost — immutable cost breakdown (404 if the batch isn't FINISHED). */
export async function getBatchCost(batchId) {
  return normalizeRaw(await request(`/api/production/batch/${batchId}/cost`));
}

/** GET /api/finance/profit-report?date_from&date_to — sales with cost + profit. */
export async function getProfitReport(dateFrom = '', dateTo = '') {
  const params = new URLSearchParams();
  if (dateFrom) params.set('date_from', dateFrom);
  if (dateTo) params.set('date_to', dateTo);
  const q = params.toString();
  return normalizeRaw(await request(`/api/finance/profit-report${q ? `?${q}` : ''}`));
}

/**
 * INSERT a new finished-goods product into inventory (qty 0) via the generic HITL executor.
 * Used by the batch wizard's "New Product" flow (create_batch requires the product to exist).
 * @param {object} data - { item_name, sku?, quantity?, unit_of_measure?, ... }
 */
export async function createInventoryProduct(data) {
  return request('/api/execute-action', {
    method: 'POST',
    body: JSON.stringify({
      payload: { action: 'INSERT', target_table: 'inventory_items', data: { quantity: 0, ...data } },
    }),
  });
}

// ============================================
// Supply Chain Management (vendors + purchase orders)
// ============================================
// The /api/scm/* endpoints are _ok()-wrapped server-side, so request() already
// returns { success, data } — no normalizeRaw() needed here.

/** GET /api/scm/kpis */
export async function getScmKpis() {
  return request('/api/scm/kpis');
}

/** GET /api/scm/vendors?active_only= */
export async function getVendors(activeOnly = false) {
  const q = activeOnly ? '?active_only=true' : '';
  return request(`/api/scm/vendors${q}`);
}

/** POST /api/scm/vendors — { name, contact_email?, contact_phone?, lead_time_days, address?, notes? } */
export async function createVendor(payload) {
  return request('/api/scm/vendors', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

/** GET /api/scm/purchase-orders?status= */
export async function getPurchaseOrders(status = '') {
  const q = status ? `?status=${encodeURIComponent(status)}` : '';
  return request(`/api/scm/purchase-orders${q}`);
}

/** POST /api/scm/purchase-orders — { item_name, quantity, unit_cost, vendor_id?, sku?, target_table?, expected_date?, notes? } */
export async function createPurchaseOrder(payload) {
  return request('/api/scm/purchase-orders', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

/** PATCH /api/scm/purchase-orders/{id}/status  (admin only) — status: SENT|RECEIVED|CANCELLED */
export async function updatePoStatus(poId, status) {
  return request(`/api/scm/purchase-orders/${poId}/status`, {
    method: 'PATCH',
    body: JSON.stringify({ status }),
  });
}

/** GET /api/scm/forecast — reorder forecast (lazy-loaded by the Forecast tab) */
export async function getScmForecast() {
  return request('/api/scm/forecast');
}

/** POST /api/scm/auto-reorder  (admin only) — manually trigger the reorder scan */
export async function runAutoReorder() {
  return request('/api/scm/auto-reorder', { method: 'POST' });
}

/** POST /api/scm/vendors/{id}/email-test  (admin only) — send a sample PO email. */
export async function testVendorEmail(vendorId) {
  return request(`/api/scm/vendors/${vendorId}/email-test`, { method: 'POST' });
}

/** GET /api/scm/email-status — whether Brevo email is configured on the server. */
export async function getEmailStatus() {
  return request('/api/scm/email-status');
}

/**
 * Create a vendor INCLUDING email fields via the dedicated endpoint.
 * @param {object} data - { name, contact_person?, contact_phone?, contact_email?,
 *                          category?, lead_time_days?, address?, notes?,
 *                          email_enabled?, is_default? }
 */
export async function createVendorFull(data) {
  return request('/api/scm/vendors', {
    method: 'POST',
    body: JSON.stringify(data),
  });
}

/**
 * Update an existing vendor's fields (e.g. email settings) via PATCH.
 * @param {number} vendorId
 * @param {object} newData - fields to change, e.g. { contact_email, email_enabled }
 */
export async function updateVendor(vendorId, newData) {
  return request(`/api/scm/vendors/${vendorId}`, {
    method: 'PATCH',
    body: JSON.stringify(newData),
  });
}

/** DELETE /api/scm/vendors/{id}  (admin only) — soft-delete (deactivate) a vendor. */
export async function deleteVendor(vendorId) {
  return request(`/api/scm/vendors/${vendorId}`, { method: 'DELETE' });
}

// ── Customers (CRM) ──────────────────────────────────────────────────────────

/** GET /api/customers — all customers (wrapped in { ok, data }). */
export async function getCustomers() {
  return request('/api/customers');
}

/** POST /api/customers — { full_name, email?, phone?, address?, company_name?, notes? } */
export async function createCustomer(data) {
  return request('/api/customers', { method: 'POST', body: JSON.stringify(data) });
}

/** PATCH /api/customers/{id} — update customer fields. */
export async function updateCustomer(customerId, data) {
  return request(`/api/customers/${customerId}`, {
    method: 'PATCH',
    body: JSON.stringify(data),
  });
}

/** DELETE /api/customers/{id}  (admin only). */
export async function deleteCustomer(customerId) {
  return request(`/api/customers/${customerId}`, { method: 'DELETE' });
}

/** POST /api/hr/employee  (admin only) — { full_name, department?, salary?, base_salary?,
 *  email?, phone?, address?, employee_code? } */
export async function createEmployee(data) {
  return request('/api/hr/employee', { method: 'POST', body: JSON.stringify(data) });
}

/** PATCH /api/admin/users/{id}/role  (admin only) — role: Admin|Manager|Cashier|Accountant */
export async function updateUserRole(userId, role) {
  return request(`/api/admin/users/${userId}/role`, {
    method: 'PATCH',
    body: JSON.stringify({ role }),
  });
}

/** GET /api/audit-log  (admin only) — immutable audit trail with filters */
export async function getAuditLog({ module = '', action = '', userId = 0, dateRange = 'this_week', limit = 100 } = {}) {
  const params = new URLSearchParams();
  if (module) params.set('module', module);
  if (action) params.set('action', action);
  if (userId) params.set('user_id', String(userId));
  if (dateRange) params.set('date_range', dateRange);
  if (limit) params.set('limit', String(limit));
  const q = params.toString();
  return request(`/api/audit-log${q ? `?${q}` : ''}`);
}
