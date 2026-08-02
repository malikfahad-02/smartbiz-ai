import { useState, useEffect, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { HiOutlineBell, HiOutlineBars3, HiOutlineXMark, HiOutlineExclamationTriangle } from 'react-icons/hi2';
import { Bell, CheckCircle, CalendarDays, Package, Sparkles } from 'lucide-react';
import useAuthStore from '@/stores/authStore';
import { authHeaders } from '@/services/api';
import { getPromptsForPath } from '../SuggestedPrompts';
import SettingsSidebar from '../SettingsSidebar';
import './TopBar.css';

const routeTitles = {
  '/': 'Dashboard',
  '/receipts': 'Receipt Scanner',
  '/chat': 'Chat Assistant',
  '/inventory': 'Inventory',
  '/sales': 'Sales',
  '/finance': 'Finance',
  '/hr': 'Human Resources',
  '/ai-dashboard': 'AI Dashboard',
};

const POLL_INTERVAL_MS = 60_000;

export default function TopBar({ onMenuClick }) {
  const location = useLocation();
  const navigate = useNavigate();
  const user = useAuthStore((s) => s.user);
  const title = routeTitles[location.pathname] || 'SmartBiz AI';

  // Navigate to the chat with the first contextual prompt for this page pre-sent.
  const askAboutPage = () => {
    const firstPrompt = getPromptsForPath(location.pathname)[0];
    navigate(`/chat?prompt=${encodeURIComponent(firstPrompt)}`);
  };

  const [alerts, setAlerts] = useState([]);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const dropdownRef = useRef(null);

  // Declared before useEffect so it's in scope for both the interval and
  // the databaseUpdated event listener.
  const fetchAlerts = async () => {
    try {
      const res = await fetch(`${import.meta.env.VITE_API_BASE || 'http://localhost:8000'}/api/inventory/alerts`, { headers: authHeaders() });
      const data = await res.json();
      // unified schema: [{ type, message, severity }]
      setAlerts(Array.isArray(data.alerts) ? data.alerts : []);
    } catch (err) {
      console.warn('[NotificationBar] Failed to fetch alerts:', err);
    }
  };

  useEffect(() => {
    fetchAlerts(); // immediate on mount

    const intervalId = setInterval(fetchAlerts, POLL_INTERVAL_MS); // fallback poll

    // Instant re-fetch whenever any HITL action succeeds
    window.addEventListener('databaseUpdated', fetchAlerts);

    // Close dropdown when clicking outside
    const outsideClick = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', outsideClick);

    return () => {
      clearInterval(intervalId);
      window.removeEventListener('databaseUpdated', fetchAlerts);
      document.removeEventListener('mousedown', outsideClick);
    };
  }, []);

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button className="topbar-menu-btn" onClick={onMenuClick}>
          <HiOutlineBars3 />
        </button>
        <div className="topbar-title-section">
          <h1 className="topbar-title">{title}</h1>
          <span className="topbar-breadcrumb">SmartBiz AI / {title}</span>
        </div>
      </div>

      <div className="topbar-right">
        {/* ── Ask AI about this page (hidden on the chat page itself) ── */}
        {location.pathname !== '/chat' && (
          <button
            type="button"
            className="topbar-ask-ai"
            onClick={askAboutPage}
            aria-label="Ask AI about this page"
            title="Ask AI about this page"
          >
            <Sparkles className="w-4 h-4" />
            <span className="topbar-ask-ai-text">Ask about this page</span>
          </button>
        )}

        {/* ── Notification Bell ─────────────────────────────── */}
        <div className="topbar-notification-wrap" ref={dropdownRef}>
          <button
            className="topbar-notification"
            onClick={() => setDropdownOpen((o) => !o)}
            title={alerts.length > 0 ? `${alerts.length} alert(s)` : 'No alerts'}
          >
            <HiOutlineBell />
            {alerts.length > 0 && (
              <span className="topbar-notification-badge">
                {alerts.length > 9 ? '9+' : alerts.length}
              </span>
            )}
          </button>

          {dropdownOpen && (
            <div className="notification-dropdown">
              <div className="notification-dropdown-header">
                <span className="notification-dropdown-title flex items-center gap-1.5">
                  <Bell className="w-4 h-4 shrink-0" />
                  Inventory Alerts
                </span>
                <button
                  className="notification-dropdown-close"
                  onClick={() => setDropdownOpen(false)}
                >
                  <HiOutlineXMark />
                </button>
              </div>

              {alerts.length === 0 ? (
                <div className="notification-empty">
                  <span className="flex items-center gap-1.5">
                    <CheckCircle className="w-4 h-4 text-emerald-400 shrink-0" />
                    All stock levels are healthy.
                  </span>
                </div>
              ) : (
                <ul className="notification-list">
                  {alerts.map((alert, i) => (
                    <li
                      key={i}
                      className="notification-item"
                      style={{
                        backgroundColor: alert.severity === 'critical' ? 'rgba(239,68,68,0.08)' : 'rgba(245,158,11,0.08)',
                        borderLeft: `3px solid ${alert.severity === 'critical' ? '#ef4444' : '#f59e0b'}`,
                      }}
                    >
                      <HiOutlineExclamationTriangle
                        className="notification-item-icon"
                        style={{ color: alert.severity === 'critical' ? '#ef4444' : '#f59e0b' }}
                      />
                      <span className="flex items-center gap-1.5" style={{ color: alert.severity === 'critical' ? '#fca5a5' : '#fbbf24' }}>
                        {alert.type === 'expiry'
                          ? <CalendarDays className="w-3.5 h-3.5 shrink-0" />
                          : <Package className="w-3.5 h-3.5 shrink-0" />
                        }
                        {alert.message}
                      </span>
                    </li>
                  ))}
                </ul>
              )}

              <div className="notification-dropdown-footer">
                <a href="/inventory" className="notification-footer-link">
                  View Inventory →
                </a>
              </div>
            </div>
          )}
        </div>

        <button
          className="topbar-user cursor-pointer hover:opacity-80 transition-opacity focus:outline-none focus:ring-2 focus:ring-blue-400 rounded-full"
          onClick={() => setIsSettingsOpen(true)}
          aria-label="Open admin settings"
          title={user?.name ?? 'Settings'}
        >
          <div className="topbar-avatar">
            {user?.name?.charAt(0) || 'A'}
          </div>
        </button>
      </div>

      <SettingsSidebar
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        currentUser={user}
      />
    </header>
  );
}
