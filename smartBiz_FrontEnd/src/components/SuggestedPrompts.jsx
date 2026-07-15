/**
 * SuggestedPrompts.jsx
 * A row of contextual, clickable prompt chips shown below the chat history.
 * The set changes with the current route. Clicking a chip sends the message
 * immediately. Chips hide once the user has sent their first message in the
 * current session (they reappear after "Clear" resets the conversation).
 */

import { useState } from 'react';
import { useLocation } from 'react-router-dom';
import { Sparkles } from 'lucide-react';
import useChatStore from '@/stores/chatStore';
import './SuggestedPrompts.css';

const PROMPT_SETS = {
  '/': [
    "What were today's total sales?",
    'Show me low stock items',
    "What's our revenue this week?",
    'Any employees absent today?',
  ],
  '/dashboard': [
    "What were today's total sales?",
    'Show me low stock items',
    "What's our revenue this week?",
    'Any employees absent today?',
  ],
  '/inventory': [
    'Show all inventory items',
    'Which items are low in stock?',
    'What is our total inventory value?',
    'Show items expiring this month',
  ],
  '/raw-materials': [
    'Show all raw materials',
    'Which raw materials are low in stock?',
    'Show raw materials by supplier',
    'What is our total raw material value?',
  ],
  '/sales': [
    "Show today's sales",
    "What were this week's total sales?",
    'Show sales for this month',
    'Who are our top customers?',
  ],
  '/finance': [
    'P&L for this month',
    'Show all expenses this week',
    'What is our net profit this month?',
    'Show revenue vs expenses',
  ],
  '/supply-chain': [
    'Show all purchase orders',
    'Show draft purchase orders',
    'Which suppliers do we have?',
    'Show received purchase orders this month',
  ],
  '/production': [
    'Show all active production batches',
    'Which batches are overdue?',
    'How many units were produced this week?',
    'Show all pending batches',
  ],
  '/hr': [
    'Show all employees',
    'Who is on leave today?',
    'Show attendance for today',
    'How many employees are active?',
  ],
  '/employees': [
    'Show all employees',
    'Who joined this month?',
    'Show inactive employees',
  ],
  '/attendance': [
    "Show today's attendance",
    'Who is absent today?',
    'Show late arrivals this week',
    'Who is on approved leave today?',
  ],
  '/customers': [
    'Show all customers',
    'Who are our newest customers?',
    'How many customers do we have?',
  ],
  '/audit-log': [
    "Show today's audit entries",
    'Show recent sales activity',
    'Show production changes today',
  ],
  default: [
    "What were today's total sales?",
    'Show low stock items',
    'Show all employees',
    'P&L for this month',
    'Show all purchase orders',
    'Which batches are overdue?',
  ],
};

/** Resolve a pathname to its prompt array. Tries the full path, then the first
 *  segment, then falls back to the default set. Exported so the TopBar's
 *  "Ask about this page" button can reuse the exact same mapping. */
export function getPromptsForPath(pathname) {
  if (PROMPT_SETS[pathname]) return PROMPT_SETS[pathname];
  const firstSeg = '/' + (pathname.split('/').filter(Boolean)[0] || '');
  if (PROMPT_SETS[firstSeg]) return PROMPT_SETS[firstSeg];
  return PROMPT_SETS.default;
}

export default function SuggestedPrompts() {
  const location = useLocation();
  const sendMessage = useChatStore((s) => s.sendMessage);
  const hasSentThisSession = useChatStore((s) => s.hasSentThisSession);
  const isTyping = useChatStore((s) => s.isTyping);

  const [clickedIdx, setClickedIdx] = useState(null);

  // Hide once the user sends a message in this live session (reappears after
  // Clear). We deliberately do NOT scan `messages` for a user turn, because
  // ChatPage hydrates persisted history on mount — which would otherwise hide
  // the chips permanently for any returning user.
  if (hasSentThisSession || isTyping) return null;

  const prompts = getPromptsForPath(location.pathname);

  const handleClick = (prompt, idx) => {
    setClickedIdx(idx);                 // brief visual feedback
    sendMessage(prompt);                // send immediately — no Enter needed
    setTimeout(() => setClickedIdx(null), 300);
  };

  return (
    <div className="suggested-prompts" role="list" aria-label="Suggested questions">
      {prompts.map((prompt, idx) => (
        <button
          key={prompt}
          type="button"
          role="button"
          aria-label={`Ask: ${prompt}`}
          className="suggested-chip"
          style={clickedIdx === idx ? { opacity: 0.6 } : undefined}
          onClick={() => handleClick(prompt, idx)}
        >
          <Sparkles size={11} className="suggested-chip-icon" />
          <span>{prompt}</span>
        </button>
      ))}
    </div>
  );
}
