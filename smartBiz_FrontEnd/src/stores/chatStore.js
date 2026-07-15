import { create } from 'zustand';
import { sendChat, confirmAction, getEmployeeById, updateEmployeeById, authHeaders, submitChatFeedback } from '@/services/api';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

// Backend metadata fields (empty_response, teach_hint, heuristic_mode, target_table,
// search_term, intent, payload) are NEVER meant to be shown to the user — only the
// human-friendly `response` text is. When the LLM occasionally leaks one of these as
// a literal line inside its own response prose (e.g. a second line
// `empty_response: "No expenses recorded..."`), strip those metadata lines so the
// bubble shows only the real sentence. Anchored on the exact field names at the start
// of a line, so ordinary prose containing a colon is untouched.
const _LEAKED_META_LINE_RE =
  /^\s*(?:empty_response|teach_hint|heuristic_mode|target_table|search_term|intent|payload)\s*[:=].*$/gim;

function stripLeakedMetadata(text) {
  if (typeof text !== 'string') return text;
  const cleaned = text.replace(_LEAKED_META_LINE_RE, '').replace(/\n{3,}/g, '\n\n').trim();
  // If stripping removed everything (whole string was metadata), keep the original
  // rather than render an empty bubble.
  return cleaned.length > 0 ? cleaned : text;
}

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
  // True once the user sends a message in THIS mounted session. Drives the
  // SuggestedPrompts visibility — restored chat history must NOT hide the chips,
  // only a fresh live send should. Reset by clearChat.
  hasSentThisSession: false,
  // Offline-resilience state (Track 2): chatError drives the StatusBanner when a
  // request fails; lastUserMessage lets the banner's Retry re-send; heuristicMode
  // is true when the last reply came from heuristics (LLM unavailable).
  chatError: null,        // null | { type: 'network' | 'server', message }
  lastUserMessage: null,
  heuristicMode: false,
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
      hasSentThisSession: true,
      lastUserMessage: text,
      chatError: null,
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
        // Distinguish a true network failure (backend unreachable) from a server
        // error (5xx) so the StatusBanner can show the right message + action.
        const errText = result.error || 'Chat request failed';
        const isNetwork = /network error|failed to fetch|is the backend running/i.test(errText);
        set((state) => ({
          messages: [...state.messages, {
            id: `error-${Date.now()}`,
            role: 'assistant',
            content: isNetwork
              ? "I couldn't reach SmartBiz AI. Please check your connection and try again."
              : 'SmartBiz AI is temporarily unavailable. Your message was not sent.',
            timestamp: new Date().toISOString(),
            intent: 'chat',
          }],
          isTyping: false,
          chatError: { type: isNetwork ? 'network' : 'server', message: errText },
        }));
        return;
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
        // Drop any metadata field the LLM leaked into its own prose (e.g. a trailing
        // `empty_response: "..."` line) so only the human-friendly sentence shows.
        responseText = stripLeakedMetadata(responseText);
        const assistantMsg = {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: responseText,
          timestamp: new Date().toISOString(),
          intent: data?.intent,
          target_table: data?.target_table || null,
          table_data: data?.table_data || null,
          file_url: data?.file_url || null,
          teach_hint: data?.teach_hint || null,
          // Feedback metadata — sent with a thumbs-down flag on this response.
          message_id: data?.message_id ?? null,
          intent_detected: data?.intent ?? null,
          payload: null,
          proactive_alerts: Array.isArray(data?.proactive_alerts) ? data.proactive_alerts : [],
        };
        set((state) => ({
          messages: [...state.messages, assistantMsg],
          isTyping: false,
          pendingAction: null,
          heuristicMode: data?.heuristic_mode === true,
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
        chatError: { type: 'network', message: err.message || 'Network error' },
      }));
    }
  },

  // Dismiss the offline-status banner (manual × or auto-timeout).
  dismissBanner: () => set({ chatError: null }),

  // Re-send the last user message (StatusBanner "Retry" / "Try anyway").
  retryLastMessage: () => {
    const { lastUserMessage, sendMessage } = get();
    set({ chatError: null });
    if (lastUserMessage) sendMessage(lastUserMessage);
  },

  // Flag an AI response (thumbs-down). Resolves the preceding user query from the
  // message list, then fires the feedback POST asynchronously — never blocks the UI.
  submitFeedback: async (assistantMsgId, feedbackType, comment = '') => {
    const { messages } = get();
    const idx = messages.findIndex((m) => m.id === assistantMsgId);
    if (idx === -1) return false;
    const assistantMsg = messages[idx];
    // The user query is the most recent user message before this assistant turn.
    let userQuery = '';
    for (let i = idx - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user') { userQuery = messages[i].content; break; }
    }
    const result = await submitChatFeedback({
      message_id: assistantMsg.message_id ?? null,
      session_id: 'default_user',
      user_query: userQuery,
      ai_response: assistantMsg.content ?? null,
      intent_detected: assistantMsg.intent_detected ?? assistantMsg.intent ?? null,
      target_table: assistantMsg.target_table ?? null,
      feedback_type: feedbackType,
      user_comment: comment || null,
    });
    return !!(result && result.success);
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
      hasSentThisSession: false,
      chatError: null,
      heuristicMode: false,
    });
  },
}));

export default useChatStore;