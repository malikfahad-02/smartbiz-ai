import { useState, useRef, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import toast from 'react-hot-toast';
import useChatStore from '@/stores/chatStore';
import { getChatHistory } from '@/services/api';
import ChatMessage from './ChatMessage';
import ChatInput from './ChatInput';
import SuggestedPrompts from '@/components/SuggestedPrompts';
import StatusBanner from '@/components/StatusBanner';
import FormTriggerModal from './FormTriggerModal';
import Button from '@/components/UI/Button';
import { HiOutlineTrash } from 'react-icons/hi2';
import { MessageSquare, Bot } from 'lucide-react';
import './ChatPage.css';

export default function ChatPage() {
  const {
    messages,
    isTyping,
    pendingAction,
    employeeToEdit,
    sendMessage,
    confirmPending,
    discardPending,
    closePending,
    clearChat,
    setEmployeeToEdit,
    saveEmployee,
    downloadPdf,
    pdfLoading,
    pendingFormTrigger,
    closeFormTrigger,
    chatError,
    heuristicMode,
    dismissBanner,
    retryLastMessage,
  } = useChatStore();
  const messagesEndRef = useRef(null);
  const [searchParams, setSearchParams] = useSearchParams();
  const promptParamSent = useRef(false);
  const [heuristicDismissed, setHeuristicDismissed] = useState(false);

  // When the assistant comes back online, allow the offline indicator to show
  // again on the next degraded turn.
  useEffect(() => {
    if (!heuristicMode) setHeuristicDismissed(false);
  }, [heuristicMode]);

  // Error banners take priority over the (lower-severity) offline indicator.
  const bannerVariant = chatError
    ? chatError.type
    : (heuristicMode && !heuristicDismissed ? 'heuristic' : null);

  // Pre-populate + auto-send a prompt passed via ?prompt= (e.g. from the TopBar
  // "Ask about this page" button). Guarded so React StrictMode's double-effect
  // in dev doesn't send twice.
  useEffect(() => {
    const incoming = searchParams.get('prompt');
    if (incoming && !promptParamSent.current) {
      promptParamSent.current = true;
      sendMessage(incoming);
      // Strip the param so a refresh doesn't re-send.
      searchParams.delete('prompt');
      setSearchParams(searchParams, { replace: true });
    }
  }, [searchParams, setSearchParams, sendMessage]);

  // Hydrate chat history from persistent storage on mount
  useEffect(() => {
    const loadHistory = async () => {
      try {
        const res = await getChatHistory('default_user');
        const msgs = res.messages || (res.data && res.data.messages);
        if (msgs && msgs.length > 0) {
          useChatStore.setState({
            messages: [
              useChatStore.getState().messages[0], // Keep the welcome message
              ...msgs.map((m, i) => ({
                id: `history-${i}`,
                role: m.role,
                content: m.content,
                timestamp: m.created_at || new Date().toISOString(),
                intent: 'chat',
              })),
            ],
          });
        }
      } catch (err) {
        console.warn('Could not load chat history:', err);
      }
    };
    loadHistory();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isTyping]);

  const handleConfirm = async (enrichedPayload) => {
    const success = await confirmPending(enrichedPayload);
    if (success) {
      toast.success('Action executed successfully!');
    } else {
      toast.error('Execution failed - check chat for details.');
    }
  };

  const handleDiscard = () => {
    discardPending();
    toast('Action discarded', { icon: '🚫' });
  };

  // Silent close — used after PDF download is shown (no "discarded" toast)
  const handleClose = () => {
    closePending();
  };

  const handleOpenForm = (form, prefilled) => {
    useChatStore.setState({ pendingFormTrigger: { form, prefilled_data: prefilled || {} } });
  };

  return (
    <div className="chat-page fade-in">
      <div className="chat-container card-static">
        {/* Header */}
        <div className="chat-header">
          <div>
            <h2 className="chat-heading flex items-center gap-2"><MessageSquare className="w-5 h-5" /> Chat Assistant</h2>
            <p className="chat-subheading">
              Ask questions, run queries, or modify your ERP data using natural language.
            </p>
          </div>
          <Button variant="ghost" size="sm" icon={HiOutlineTrash} onClick={clearChat}>
            Clear
          </Button>
        </div>

        {/* Messages */}
        <div className="chat-messages">
          {messages.map((msg) => (
            <ChatMessage
              key={msg.id}
              message={msg}
              pendingAction={(msg.payload || msg.pendingActionData) ? pendingAction : null}
              onConfirm={handleConfirm}
              onDiscard={handleDiscard}
              onClose={handleClose}
              onDownloadPdf={downloadPdf}
              pdfLoading={pdfLoading}
              onOpenForm={handleOpenForm}
            />
          ))}

          {/* Typing indicator */}
          {isTyping && (
            <div className="chat-typing">
              <div className="chat-typing-avatar"><Bot className="w-5 h-5" /></div>
              <div className="chat-typing-dots">
                <span className="typing-dot" />
                <span className="typing-dot" />
                <span className="typing-dot" />
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Contextual suggestions (hide after first message) */}
        <SuggestedPrompts />

        {/* Degraded-state banner (network/server error or offline mode) */}
        {bannerVariant && (
          <StatusBanner
            key={bannerVariant}
            variant={bannerVariant}
            onAction={retryLastMessage}
            onDismiss={() => {
              if (bannerVariant === 'heuristic') setHeuristicDismissed(true);
              else dismissBanner();
            }}
          />
        )}

        {/* Input */}
        <ChatInput onSend={sendMessage} disabled={isTyping} />
      </div>

      {/* Employee Edit Modal */}
      {employeeToEdit && (
        <EmployeeEditModal
          employee={employeeToEdit}
          onClose={() => setEmployeeToEdit(null)}
          onSave={async (updatedFields) => {
            const success = await saveEmployee(employeeToEdit.employee_id || employeeToEdit.id, updatedFields);
            if (success) {
              toast.success(`Employee #${employeeToEdit.employee_id || employeeToEdit.id} updated!`);
            } else {
              toast.error('Failed to update employee.');
            }
          }}
        />
      )}

      {/* Form Trigger Modal — opened by open_form AI intent */}
      {pendingFormTrigger && (
        <FormTriggerModal
          form={pendingFormTrigger.form}
          prefilledData={pendingFormTrigger.prefilled_data}
          onClose={closeFormTrigger}
        />
      )}
    </div>
  );
}

// ── Inline Employee Edit Modal ──────────────────────────────────────────────
function EmployeeEditModal({ employee, onClose, onSave }) {
  const NON_EDITABLE = ['id', 'employee_id', 'created_at', 'updated_at', 'joining_date'];
  const editableFields = Object.keys(employee).filter((k) => !NON_EDITABLE.includes(k));

  const [formData, setFormData] = useState(
    Object.fromEntries(editableFields.map((k) => [k, employee[k]]))
  );

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(0,0,0,0.5)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 1000,
      }}
    >
      <div
        style={{
          background: '#fff',
          borderRadius: '12px',
          padding: '28px',
          minWidth: '420px',
          maxWidth: '560px',
          width: '90%',
          boxShadow: '0 20px 60px rgba(0,0,0,0.3)',
        }}
      >
        <h2 style={{ margin: '0 0 6px', fontSize: '1.2rem', fontWeight: 700 }}>
          ✏️ Edit Employee #{employee.employee_id || employee.id}
        </h2>
        <p style={{ margin: '0 0 20px', fontSize: '0.82rem', color: '#888' }}>
          Live data from database. Edit any field and click Save.
        </p>

        {editableFields.map((key) => (
          <div key={key} style={{ marginBottom: '14px' }}>
            <label
              style={{
                display: 'block',
                fontSize: '0.78rem',
                fontWeight: 600,
                color: '#555',
                marginBottom: '4px',
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
              }}
            >
              {key.replace(/_/g, ' ')}
            </label>
            <input
              type={key.toLowerCase().includes('date') ? 'date' : typeof formData[key] === 'number' ? 'number' : 'text'}
              value={key.toLowerCase().includes('date') ? (formData[key] ? String(formData[key]).slice(0, 10) : '') : (formData[key] ?? '')}
              onChange={(e) =>
                setFormData((prev) => ({
                  ...prev,
                  [key]:
                    e.target.type === 'number'
                      ? parseFloat(e.target.value) || 0
                      : e.target.value,
                }))
              }
              style={{
                width: '100%',
                padding: '9px 12px',
                borderRadius: '7px',
                border: '1.5px solid rgba(255,255,255,0.1)',
                fontSize: '0.95rem',
                outline: 'none',
                boxSizing: 'border-box',
                transition: 'border-color 0.2s',
                background: '#1a2235',
                color: '#f1f5f9',
                colorScheme: 'dark',
              }}
              onFocus={(e) => (e.target.style.borderColor = '#4f8ef7')}
              onBlur={(e) => (e.target.style.borderColor = '#ddd')}
            />
          </div>
        ))}

        <div style={{ display: 'flex', gap: '10px', justifyContent: 'flex-end', marginTop: '22px' }}>
          <button
            onClick={onClose}
            style={{
              padding: '9px 20px',
              borderRadius: '7px',
              border: '1.5px solid #ddd',
              background: '#fff',
              cursor: 'pointer',
              fontWeight: 600,
              color: '#555',
            }}
          >
            Cancel
          </button>
          <button
            onClick={() => onSave(formData)}
            style={{
              padding: '9px 22px',
              borderRadius: '7px',
              border: 'none',
              background: '#4f8ef7',
              color: '#fff',
              cursor: 'pointer',
              fontWeight: 700,
              fontSize: '0.95rem',
            }}
          >
            Save Changes
          </button>
        </div>
      </div>
    </div>
  );
}