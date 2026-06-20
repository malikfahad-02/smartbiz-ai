import { create } from 'zustand';
import { sendChat, confirmAction, getEmployeeById, updateEmployeeById, authHeaders } from '@/services/api';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

const useChatStore = create((set, get) => ({
  messages: [
    {
      id: 'welcome',
      role: 'assistant',
      content:
        "Welcome to SmartBiz AI! I am your ERP assistant. Ask me anything about inventory, sales, finance, or HR - or give me a command like \"Add 10 espresso beans\" to modify the database.",
      timestamp: new Date().toISOString(),
      intent: 'chat',
    },
  ],
  isTyping: false,
  pendingAction: null,
  employeeToEdit: null,
  lastTableData: null,
  pdfLoading: false,
  pendingFormTrigger: null,

  setEmployeeToEdit: (emp) => set({ employeeToEdit: emp }),

  downloadPdf: async (tableData) => {
    if (!tableData) return;
    set({ pdfLoading: true });
    try {
      const res = await fetch(`${API_BASE}/api/reports/generate`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(tableData),
      });
      const result = await res.json();
      if (result.pdf_url) {
        const fileRes = await fetch(`${API_BASE}${result.pdf_url}`, { headers: authHeaders() });
        const blob = await fileRes.blob();
        const blobUrl = window.URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = blobUrl;
        link.download = (tableData.title || 'report').replace(/\s+/g, '_') + '.pdf';
        link.style.display = 'none';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        window.URL.revokeObjectURL(blobUrl);
      }
    } catch (err) {
      console.error('[chatStore] downloadPdf error:', err);
    } finally {
      set({ pdfLoading: false });
    }
  },

  fetchAndShowEmployee: async (id) => {
    try {
      const result = await getEmployeeById(id);
      if (!result.success) {
        set((state) => ({
          messages: [...state.messages, {
            id: `sys-${Date.now()}`,
            role: 'assistant',
            content: `❌ ${result.error || 'Employee not found.'}`,
            timestamp: new Date().toISOString(),
            intent: 'chat',
          }],
        }));
        return;
      }
      const data = result.data;
      set({ employeeToEdit: { id, ...data } });
    } catch (e) {
      console.error('Employee fetch failed:', e);
    }
  },

  saveEmployee: async (employeeId, updatedFields) => {
    const result = await updateEmployeeById(employeeId, updatedFields);
    const inner = result.data || {};
    if (inner.success) {
      set((state) => ({
        messages: [...state.messages, {
          id: `sys-${Date.now()}`,
          role: 'assistant',
          content: `✅ Employee #${employeeId} updated successfully.`,
          timestamp: new Date().toISOString(),
          intent: 'chat',
        }],
        employeeToEdit: null,
      }));
      return true;
    }
    return false;
  },

  sendMessage: async (text) => {
    if (!text.trim()) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: text,
      timestamp: new Date().toISOString(),
    };

    set((state) => ({
      messages: [...state.messages, userMsg],
      isTyping: true,
    }));

    // ── Employee ID detection — intercept before LLM call
    // Only trigger for messages that are explicitly about an employee
    const isEmployeeContext = /\bemployee\b/i.test(text) || /\bstaff\b/i.test(text) || /\bworker\b/i.test(text);
    const idMatch = isEmployeeContext
      ? (text.match(/\bid[=:\s#]?\s*(\d+)/i) || text.match(/employee\s+(\d+)/i))
      : null;

    if (idMatch) {
      const employeeId = parseInt(idMatch[1], 10);
      set({ isTyping: false });
      get().fetchAndShowEmployee(employeeId);
      return;
    }

    try {
      // Build history for the API (last 20 messages, role + content only)
      const history = get()
        .messages.slice(-20)
        .map((m) => ({ role: m.role, content: m.content }));

      const result = await sendChat(text, history);

      if (!result.success) {
        throw new Error(result.error || 'Chat request failed');
      }

      const data = result.data;
      // DEBUG: log what the API returns — remove once confirmed working
      console.log('[chat] intent:', data?.intent, '| table_data:', data?.table_data ? '✓' : '✗ null/undefined');

      // ── HITL confirmation: ANY response carrying a non-null pending_action ──
      // Generic by design (production orders today, future intents tomorrow) —
      // we key off pending_action presence, not a hardcoded intent string, so a
      // new pending_action intent never silently falls through to plain chat again.
      if (data?.pending_action) {
        const pa = data.pending_action;
        const assistantMsg = {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: pa.preview_text || data.response || 'Please review and confirm below.',
          timestamp: new Date().toISOString(),
          intent: data.intent || 'pending_action',
          pendingActionData: pa,
          proactive_alerts: [],
        };
        set((state) => ({
          messages: [...state.messages, assistantMsg],
          isTyping: false,
          pendingAction: pa,
        }));
        return;
      }
      //    chat response (happens when LLM outputs JSON but extraction failed),
      //    re-parse and reroute to the modify_db branch.
      if (data.intent !== 'modify_db' && typeof data.response === 'string') {
        try {
          const jsonMatch = data.response.match(/\{[\s\S]*"intent"\s*:\s*"modify_db"[\s\S]*\}/);
          if (jsonMatch) {
            const embedded = JSON.parse(jsonMatch[0]);
            if (embedded.intent === 'modify_db' && embedded.payload) {
              data.intent = embedded.intent;
              data.payload = embedded.payload;
              data.response = embedded.response || null;
              data.target_table =
                embedded.target_table || embedded.payload?.target_table || null;
            }
          }
        } catch (_) {
          // Not valid JSON — continue with normal flow
        }
      }

      if (data?.intent === 'open_form') {
        const assistantMsg = {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: data.message || 'Opening the form for you.',
          timestamp: new Date().toISOString(),
          intent: 'open_form',
          form: data.form,
          prefilled_data: data.prefilled_data || {},
        };
        set((state) => ({
          messages: [...state.messages, assistantMsg],
          isTyping: false,
          pendingFormTrigger: { form: data.form, prefilled_data: data.prefilled_data || {} },
        }));
        return;
      }

      if (data?.intent === 'chat' && data?.response === 'pdf_of_last_result') {
        const { lastTableData, downloadPdf } = get();
        if (lastTableData) {
          downloadPdf(lastTableData);
        } else {
          set((state) => ({
            messages: [...state.messages, {
              id: `sys-${Date.now()}`,
              role: 'assistant',
              content: '\u26a0\ufe0f No data table to export yet. Run a query first, then ask for a PDF.',
              timestamp: new Date().toISOString(),
              intent: 'chat',
            }],
          }));
        }
        set({ isTyping: false });
        return;
      }

      if (data?.intent === 'modify_db' && data?.payload) {
        // HITL interception: show clean message, never raw JSON
        const actionLabel =
          (data.payload.action || 'MODIFY') + ' on ' + (data.payload.target_table || 'database');
        // Sanitize: if data.response looks like raw JSON, replace it
        let displayText = data.response || '';
        if (displayText.trimStart().startsWith('{') || displayText.trimStart().startsWith('[')) {
          displayText = '';
        }
        const assistantMsg = {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: displayText || `Action pending: **${actionLabel}**. Please review and confirm below.`,
          timestamp: new Date().toISOString(),
          intent: data.intent,
          target_table: data.target_table || null,
          payload: data.payload,
          proactive_alerts: Array.isArray(data.proactive_alerts) ? data.proactive_alerts : [],
        };
        set((state) => ({
          messages: [...state.messages, assistantMsg],
          isTyping: false,
          pendingAction: data.payload,
        }));
      } else {
        // Normal chat or read_db response — strip any leaked JSON payloads
        let responseText = data?.response ?? data?.message ?? 'Done.';
        // If the entire response is raw JSON, show a fallback instead
        if (typeof responseText === 'string' && responseText.trimStart().startsWith('{')) {
          try {
            const parsed = JSON.parse(responseText);
            if (parsed.intent || parsed.payload || parsed.action) {
              responseText = 'Done.';
            }
          } catch (_) {
            // Not valid JSON — use as-is
          }
        }
        const assistantMsg = {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: responseText,
          timestamp: new Date().toISOString(),
          intent: data?.intent,
          target_table: data?.target_table || null,
          table_data: data?.table_data || null,
          file_url: data?.file_url || null,
          payload: null,
          proactive_alerts: Array.isArray(data?.proactive_alerts) ? data.proactive_alerts : [],
        };
        set((state) => ({
          messages: [...state.messages, assistantMsg],
          isTyping: false,
          pendingAction: null,
          ...(data?.table_data ? { lastTableData: data.table_data } : {}),
        }));
      }
    } catch (err) {
      const errorMsg = {
        id: `error-${Date.now()}`,
        role: 'assistant',
        content: 'Sorry, something went wrong: ' + (err.message || 'Unknown error'),
        timestamp: new Date().toISOString(),
        intent: 'chat',
      };
      set((state) => ({
        messages: [...state.messages, errorMsg],
        isTyping: false,
      }));
    }
  },

  confirmPending: async (enrichedPayload) => {
    const { pendingAction } = get();
    const payloadToSend = enrichedPayload || pendingAction;
    if (!payloadToSend) return false;

    try {
      const result = await confirmAction(payloadToSend);
      // Generic success check: standard actions return data.ok; the production
      // batch action returns data.success. Accept either so every action_type
      // routes through this one confirm path.
      const success = result.success && result.data && (result.data.ok || result.data.success);

      // Instantly notify all UI components (e.g. notification bell) that a
      // DB write succeeded — removes up to 60 s of polling lag.
      if (success) {
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
      }

      const msg = success
        ? result.data.message
        : (result.data && result.data.message) || result.error || 'Execution failed';

      const sysMsg = {
        id: `sys-${Date.now()}`,
        role: 'assistant',
        content: success ? ('Action confirmed: ' + msg) : ('Action failed: ' + msg),
        timestamp: new Date().toISOString(),
        intent: 'chat',
      };

      set((state) => ({
        messages: [...state.messages, sysMsg],
        pendingAction: null,
      }));

      return success;
    } catch (err) {
      const errorMsg = {
        id: `sys-${Date.now()}`,
        role: 'assistant',
        content: 'Execution error: ' + err.message,
        timestamp: new Date().toISOString(),
        intent: 'chat',
      };
      set((state) => ({
        messages: [...state.messages, errorMsg],
        pendingAction: null,
      }));
      return false;
    }
  },

  discardPending: () => {
    const discardMsg = {
      id: `sys-${Date.now()}`,
      role: 'assistant',
      content: 'Action discarded. No changes were made.',
      timestamp: new Date().toISOString(),
      intent: 'chat',
    };
    set((state) => ({
      messages: [...state.messages, discardMsg],
      pendingAction: null,
    }));
  },

  // Silent close — used after a sale PDF is shown; no "discarded" message
  closePending: () => {
    set({ pendingAction: null });
  },

  closeFormTrigger: () => set({ pendingFormTrigger: null }),

  clearChat: () => {
    set({
      messages: [
        {
          id: 'welcome',
          role: 'assistant',
          content: "Chat cleared! I am ready for new questions.",
          timestamp: new Date().toISOString(),
          intent: 'chat',
        },
      ],
      pendingAction: null,
    });
  },
}));

export default useChatStore;