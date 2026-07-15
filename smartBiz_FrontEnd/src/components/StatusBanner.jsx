/**
 * StatusBanner.jsx
 * A dismissible degraded-state banner shown above the chat input.
 *
 * Three variants:
 *   - network: backend unreachable (red tint + Retry)
 *   - server:  5xx — message not sent (softer + Try anyway)
 *   - heuristic: LLM offline, heuristics answering (info — no action button)
 *
 * Appears/disappears with a smooth max-height transition, auto-dismisses after
 * 10s if the user doesn't interact, and has a manual × close button.
 */

import { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import './StatusBanner.css';

const VARIANTS = {
  network: {
    className: 'status-banner-error',
    text: '⚠️ Could not reach SmartBiz AI — check your internet connection.',
    action: 'Retry',
  },
  server: {
    className: 'status-banner-warn',
    text: 'SmartBiz AI is temporarily unavailable. Your message was not sent. The system is using offline mode — basic queries may still work.',
    action: 'Try anyway',
  },
  heuristic: {
    className: 'status-banner-info',
    text: '⚡ AI running in offline mode — complex queries may be limited.',
    action: null,
  },
};

export default function StatusBanner({ variant, onAction, onDismiss }) {
  const config = VARIANTS[variant];
  // `show` drives the max-height transition; mount/unmount is owned by the caller.
  const [show, setShow] = useState(false);
  const timerRef = useRef(null);

  useEffect(() => {
    // Trigger the slide-in on next frame so the transition runs.
    const raf = requestAnimationFrame(() => setShow(true));
    // Auto-dismiss after 10s of no interaction.
    timerRef.current = setTimeout(() => handleClose(), 10000);
    return () => {
      cancelAnimationFrame(raf);
      if (timerRef.current) clearTimeout(timerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleClose = () => {
    if (timerRef.current) clearTimeout(timerRef.current);
    setShow(false);
    // Allow the collapse transition to finish before unmounting.
    setTimeout(() => onDismiss?.(), 260);
  };

  if (!config) return null;

  return (
    <div className={`status-banner ${show ? 'open' : ''}`} role="status" aria-live="polite">
      <div className={`status-banner-inner ${config.className}`}>
        <span className="status-banner-text">{config.text}</span>
        <div className="status-banner-actions">
          {config.action && (
            <button
              type="button"
              className="status-banner-action"
              onClick={() => { onAction?.(); }}
            >
              {config.action}
            </button>
          )}
          <button
            type="button"
            className="status-banner-close"
            aria-label="Dismiss"
            onClick={handleClose}
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
