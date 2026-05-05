import { useState, useRef, useEffect } from 'react';
import { HiOutlinePaperAirplane, HiOutlineCpuChip, HiOutlineTrash } from 'react-icons/hi2';
import ReactMarkdown from 'react-markdown';
import Button from '@/components/UI/Button';
import Badge from '@/components/UI/Badge';
import './AIDashboardPage.css';

const mockLog = [
  { id: 1, query: 'Show all inventory items', response: 'Returned 20 inventory items', timestamp: '2026-04-18T14:00:00' },
  { id: 2, query: 'Add 5 cups of oat milk', response: 'Added 5 units to Oat Milk', timestamp: '2026-04-18T13:30:00' },
  { id: 3, query: 'How many espresso beans?', response: 'Current stock: 45 units', timestamp: '2026-04-18T13:00:00' },
  { id: 4, query: 'Remove 2 croissants', response: 'Removed 2 units from Croissant', timestamp: '2026-04-18T12:30:00' },
  { id: 5, query: 'Update price of vanilla syrup to 48000', response: 'Updated unit_cost to 48000', timestamp: '2026-04-18T12:00:00' },
];

export default function AIDashboardPage() {
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      content: '🤖 **AI Inventory Dashboard**\n\nThis is the legacy NL inventory interface. Talk to me about inventory operations:\n- Query stock levels\n- Add/remove items\n- Update prices\n- Search by product name',
    },
  ]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isTyping]);

  const handleSend = async () => {
    if (!input.trim() || isTyping) return;
    const text = input.trim();
    setInput('');

    setMessages((m) => [...m, { id: `u-${Date.now()}`, role: 'user', content: text }]);
    setIsTyping(true);

    await new Promise((r) => setTimeout(r, 1000));

    let response = "I've processed your request. The inventory has been updated accordingly.";
    if (text.toLowerCase().includes('show') || text.toLowerCase().includes('how many')) {
      response = '| Item | SKU | Quantity | Unit Cost |\n|------|-----|----------|-----------|\n| Espresso Beans | CB-ESP-001 | 45 | Rp 85,000 |\n| Oat Milk | CB-OAT-003 | 35 | Rp 32,000 |';
    }

    setMessages((m) => [...m, { id: `a-${Date.now()}`, role: 'assistant', content: response }]);
    setIsTyping(false);
  };

  return (
    <div className="ai-dash-page fade-in">
      <div className="ai-dash-split">
        {/* Chat Panel */}
        <div className="ai-dash-chat card-static">
          <div className="ai-dash-chat-header">
            <HiOutlineCpuChip />
            <h3>NL Inventory Interface</h3>
            <Badge variant="purple">Legacy API</Badge>
          </div>

          <div className="ai-dash-messages">
            {messages.map((msg) => (
              <div key={msg.id} className={`ai-msg ${msg.role === 'user' ? 'ai-msg-user' : 'ai-msg-bot'}`}>
                <div className={`ai-msg-bubble ${msg.role}`}>
                  {msg.role === 'user' ? (
                    <p>{msg.content}</p>
                  ) : (
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  )}
                </div>
              </div>
            ))}

            {isTyping && (
              <div className="ai-msg ai-msg-bot">
                <div className="ai-msg-bubble assistant">
                  <div className="chat-typing-dots" style={{ padding: '4px 0' }}>
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                  </div>
                </div>
              </div>
            )}

            <div ref={endRef} />
          </div>

          <div className="ai-dash-input-wrap">
            <input
              className="input"
              placeholder="Ask about inventory..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSend()}
            />
            <button
              className={`chat-send-btn ${input.trim() ? 'active' : ''}`}
              onClick={handleSend}
              disabled={!input.trim() || isTyping}
            >
              <HiOutlinePaperAirplane />
            </button>
          </div>
        </div>

        {/* Log Panel */}
        <div className="ai-dash-log card-static">
          <div className="ai-dash-log-header">
            <h3>Chat Log</h3>
            <span className="ai-dash-log-count">Last {mockLog.length} interactions</span>
          </div>

          <div className="ai-dash-log-list">
            {mockLog.map((entry) => (
              <div key={entry.id} className="ai-log-item">
                <div className="ai-log-query">
                  <Badge variant="blue" size="sm">Query</Badge>
                  <span>{entry.query}</span>
                </div>
                <div className="ai-log-response">
                  <Badge variant="green" size="sm">Response</Badge>
                  <span>{entry.response}</span>
                </div>
                <span className="ai-log-time">
                  {new Date(entry.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
