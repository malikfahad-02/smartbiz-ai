// ============================================
// SmartBiz AI - API Service Layer (Production)
// ============================================
// Connects to FastAPI backend at localhost:8000.
// All functions return { success: bool, data: object }.

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

/**
 * Generic fetch wrapper with error handling.
 */
async function request(url, options = {}) {
  try {
    const isFormData = options.body instanceof FormData;
    const res = await fetch(`${API_BASE}${url}`, {
      ...options,
      headers: {
        ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
        ...options.headers,
      },
    });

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
