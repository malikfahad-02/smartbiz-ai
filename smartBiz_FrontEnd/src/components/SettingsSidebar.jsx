import { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Settings, X, ShieldCheck, CalendarOff, User, KeyRound, Info,
  CheckCircle, AlertCircle, Building2, GraduationCap, CalendarDays, Brain, Sparkles,
} from 'lucide-react';
import { authHeaders } from '@/services/api';

const API = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

// ── Tab definitions ───────────────────────────────────────────────────────────
const TABS = [
  { id: 'login_requests', label: 'Login Requests',  icon: ShieldCheck },
  { id: 'leaves',         label: 'Approved Leaves', icon: CalendarOff },
  { id: 'profile',        label: 'Update Profile',  icon: User        },
  { id: 'password',       label: 'Change Password', icon: KeyRound    },
  { id: 'about',          label: 'About',           icon: Info        },
];

// ── Static team & supervisor info ─────────────────────────────────────────────
const TEAM_MEMBERS = [
  { name: 'Fahad Hassan',        role: 'Backend'  },
  { name: 'Muhammad Awais Khan', role: 'Frontend' },
  { name: 'Yazdan Ali',          role: 'Database' },
];
const SUPERVISOR = { name: "Ma'am Gul-e-Laraib", title: 'Academic Supervisor' };

const ROLE_OPTIONS = ['Admin', 'Manager', 'Cashier', 'Accountant'];
const VALID_ROLES = new Set(ROLE_OPTIONS);

// ═════════════════════════════════════════════════════════════════════════════
// SettingsSidebar
// Props:
//   isOpen      — boolean: controls slide-in/out
//   onClose     — function: called to close the sidebar
//   currentUser — object: { id, name, email, role, ... } from authStore
// ═════════════════════════════════════════════════════════════════════════════
export default function SettingsSidebar({ isOpen, onClose, currentUser }) {
  const [activeTab,      setActiveTab]      = useState('login_requests');
  const [pendingUsers,   setPendingUsers]   = useState([]);
  const [approvedLeaves, setApprovedLeaves] = useState([]);
  const [activeUsers,    setActiveUsers]    = useState([]);
  // Per-pending-user selected role (defaults to their requested role).
  const [roleSel,        setRoleSel]        = useState({});
  const [profileForm,    setProfileForm]    = useState({
    name:  currentUser?.name  ?? '',
    email: currentUser?.email ?? '',
  });
  const [passwordForm, setPasswordForm] = useState({
    current_password: '',
    new_password:     '',
    confirm_password: '',
  });
  const [feedback, setFeedback] = useState('');
  const [loading,  setLoading]  = useState(false);
  const sidebarRef = useRef(null);
  const navigate = useNavigate();

  // Replay the first-login product tour. Clears the localStorage key (so it also
  // survives a refresh), closes settings, and signals the dashboard to show it.
  const handleTakeTour = () => {
    const uid = currentUser?.id ?? currentUser?.user_id;
    if (uid) localStorage.removeItem(`smartbiz_onboarding_done_${uid}`);
    onClose();
    navigate('/app');
    window.dispatchEvent(new CustomEvent('smartbiz:start-tour'));
  };

  // Sync profileForm when currentUser changes (e.g. after login)
  useEffect(() => {
    setProfileForm({
      name:  currentUser?.name  ?? '',
      email: currentUser?.email ?? '',
    });
  }, [currentUser]);

  // ── Escape key closes sidebar ───────────────────────────────────────────────
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    if (isOpen) window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose]);

  // ── Prevent body scroll when open ──────────────────────────────────────────
  useEffect(() => {
    document.body.style.overflow = isOpen ? 'hidden' : '';
    return () => { document.body.style.overflow = ''; };
  }, [isOpen]);

  // ── Focus trap: move focus into sidebar when open, cycle on Tab ────────────
  useEffect(() => {
    if (!isOpen || !sidebarRef.current) return;
    const focusable = sidebarRef.current.querySelectorAll(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );
    const first = focusable[0];
    const last  = focusable[focusable.length - 1];
    first?.focus();

    const trap = (e) => {
      if (e.key !== 'Tab') return;
      if (e.shiftKey) {
        if (document.activeElement === first) { e.preventDefault(); last?.focus(); }
      } else {
        if (document.activeElement === last)  { e.preventDefault(); first?.focus(); }
      }
    };
    document.addEventListener('keydown', trap);
    return () => document.removeEventListener('keydown', trap);
  }, [isOpen]);

  // ── Fetch data when tab activates ───────────────────────────────────────────
  useEffect(() => {
    if (!isOpen) return;
    setFeedback('');
    if (activeTab === 'login_requests') { fetchPendingUsers(); fetchActiveUsers(); }
    if (activeTab === 'leaves')         fetchApprovedLeaves();
  }, [activeTab, isOpen]);

  // ── API helpers ─────────────────────────────────────────────────────────────
  const fetchPendingUsers = async () => {
    try {
      const res  = await fetch(`${API}/api/admin/pending-users`, { headers: authHeaders() });
      const json = await res.json();
      const list = Array.isArray(json.data) ? json.data : [];
      setPendingUsers(list);
      // Seed each pending row's role dropdown with the requested role (or Cashier).
      setRoleSel((prev) => {
        const next = { ...prev };
        for (const u of list) {
          if (next[u.id] === undefined) next[u.id] = VALID_ROLES.has(u.role) ? u.role : 'Cashier';
        }
        return next;
      });
    } catch (err) {
      console.error('[SettingsSidebar] fetchPendingUsers failed:', err);
    }
  };

  const fetchActiveUsers = async () => {
    try {
      // Reuse the Admin-only /api/data/users read (hashed_password is stripped server-side).
      const res  = await fetch(`${API}/api/data/users`, { headers: authHeaders() });
      const json = await res.json();
      const list = Array.isArray(json.data) ? json.data : [];
      setActiveUsers(list.filter((u) => u.is_approved));
    } catch (err) {
      console.error('[SettingsSidebar] fetchActiveUsers failed:', err);
    }
  };

  const fetchApprovedLeaves = async () => {
    try {
      const res  = await fetch(`${API}/api/admin/approved-leaves`, { headers: authHeaders() });
      const json = await res.json();
      setApprovedLeaves(Array.isArray(json.data) ? json.data : []);
    } catch (err) {
      console.error('[SettingsSidebar] fetchApprovedLeaves failed:', err);
    }
  };

  const handleApprove = async (userId) => {
    try {
      const res  = await fetch(`${API}/api/admin/approve-user/${userId}`, { method: 'POST', headers: authHeaders() });
      const json = await res.json();
      if (!json.success) {
        setFeedback(`ERROR: ${json.detail || 'Failed to approve user.'}`);
        return;
      }
      // Then assign the selected role (defaults to the requested role).
      const chosen = roleSel[userId] || 'Cashier';
      const roleRes = await fetch(`${API}/api/admin/users/${userId}/role`, {
        method: 'PATCH',
        headers: { ...authHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: chosen }),
      });
      const roleJson = await roleRes.json();
      setPendingUsers((prev) => prev.filter((u) => u.id !== userId));
      fetchActiveUsers();
      if (roleJson.success) {
        setFeedback(`SUCCESS: User approved as ${chosen}.`);
      } else {
        setFeedback(`SUCCESS: User approved (role assignment failed — defaulted to Cashier).`);
      }
    } catch (err) {
      console.error('[SettingsSidebar] handleApprove failed:', err);
      setFeedback('ERROR: Failed to approve user. Try again.');
    }
  };

  const handleChangeRole = async (userId, newRole, name, oldRole) => {
    if (newRole === oldRole) return;
    if (!window.confirm(`Change ${name}'s role from ${oldRole} to ${newRole}?`)) return;
    try {
      const res  = await fetch(`${API}/api/admin/users/${userId}/role`, {
        method: 'PATCH',
        headers: { ...authHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: newRole }),
      });
      const json = await res.json();
      if (json.success) {
        setActiveUsers((prev) => prev.map((u) => (u.id === userId ? { ...u, role: newRole } : u)));
        setFeedback(`SUCCESS: ${name}'s role changed to ${newRole}. (Takes effect on their next login.)`);
      } else {
        setFeedback(`ERROR: ${json.detail || 'Failed to change role.'}`);
      }
    } catch (err) {
      console.error('[SettingsSidebar] handleChangeRole failed:', err);
      setFeedback('ERROR: Failed to change role. Try again.');
    }
  };

  const handleProfileSave = async () => {
    if (!currentUser?.id) return;
    setLoading(true);
    try {
      const res  = await fetch(`${API}/api/users/update-profile`, {
        method:  'PUT',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body:    JSON.stringify({
          user_id: currentUser.id,
          name:    profileForm.name,
          email:   profileForm.email,
        }),
      });
      const json = await res.json();
      if (json.success) {
        setFeedback('SUCCESS: Profile updated successfully.');
      } else {
        setFeedback(`ERROR: ${json.detail || json.data?.message || 'Update failed.'}`);
      }
    } catch (err) {
      console.error('[SettingsSidebar] handleProfileSave failed:', err);
      setFeedback('ERROR: Network error. Try again.');
    } finally {
      setLoading(false);
    }
  };

  const handlePasswordChange = async () => {
    // Client-side validation first — no API call made if invalid
    if (passwordForm.new_password !== passwordForm.confirm_password) {
      setFeedback('ERROR: New passwords do not match.'); return;
    }
    if (passwordForm.new_password.length < 8) {
      setFeedback('ERROR: New password must be at least 8 characters.'); return;
    }
    if (!currentUser?.id) return;
    setLoading(true);
    try {
      const res  = await fetch(`${API}/api/users/change-password`, {
        method:  'PUT',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body:    JSON.stringify({
          user_id:          currentUser.id,
          current_password: passwordForm.current_password,
          new_password:     passwordForm.new_password,
        }),
      });
      const json = await res.json();
      if (json.success) {
        setFeedback('SUCCESS: Password changed successfully.');
        setPasswordForm({ current_password: '', new_password: '', confirm_password: '' });
      } else {
        setFeedback(`ERROR: ${json.detail || json.data?.message || 'Failed to change password.'}`);
      }
    } catch (err) {
      console.error('[SettingsSidebar] handlePasswordChange failed:', err);
      setFeedback('ERROR: Network error. Try again.');
    } finally {
      setLoading(false);
    }
  };

  // ── Reusable class strings (dark glass-morphism theme matching app design system) ──
  const inputCls =
    'w-full px-3 py-2.5 rounded-lg text-sm ' +
    'bg-[#1a2235] border border-white/[0.08] text-[#f1f5f9] ' +
    'placeholder:text-[#475569] ' +
    'focus:outline-none focus:border-blue-500/50 focus:ring-1 focus:ring-blue-500/20 ' +
    'transition-all duration-150';

  const labelCls = 'block text-xs font-semibold text-[#94a3b8] uppercase tracking-wider mb-1.5';

  const btnPrimary =
    'w-full py-2.5 px-4 rounded-lg font-semibold text-sm text-white ' +
    'bg-gradient-to-r from-blue-500 to-purple-600 ' +
    'hover:shadow-[0_0_20px_rgba(59,130,246,0.35)] hover:-translate-y-px ' +
    'transition-all duration-200 ' +
    'disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:translate-y-0 disabled:hover:shadow-none';

  // ═══════════════════════════════════════════════════════════════════════════
  // RENDER
  // ═══════════════════════════════════════════════════════════════════════════
  return (
    <>
      {/* ── Backdrop ── */}
      <div
        className={
          'fixed inset-0 bg-black/60 backdrop-blur-sm z-40 ' +
          'transition-opacity duration-300 ' +
          (isOpen ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none')
        }
        onClick={onClose}
        aria-hidden="true"
      />

      {/* ── Sidebar drawer ── */}
      <div
        ref={sidebarRef}
        role="dialog"
        aria-modal="true"
        aria-label="Admin Settings"
        className={
          'fixed inset-y-0 right-0 h-screen w-[450px] ' +
          'bg-[#111827] border-l border-white/[0.08] ' +
          'shadow-[0_16px_48px_rgba(0,0,0,0.6)] z-50 ' +
          'flex flex-col ' +
          'transform transition-transform duration-300 ease-in-out ' +
          (isOpen ? 'translate-x-0' : 'translate-x-full')
        }
      >
        {/* ── Header ── */}
        <div className="flex items-center justify-between px-5 py-4 bg-[#0a0e1a] border-b border-white/[0.04] shrink-0">
          <div>
            <h2 className="text-[#f1f5f9] font-bold text-base tracking-wide flex items-center gap-2">
              <Settings className="w-4 h-4 shrink-0" />
              Admin Panel
            </h2>
            <p className="text-[#94a3b8] text-xs mt-0.5">{currentUser?.name ?? 'Administrator'}</p>
          </div>
          <button
            onClick={onClose}
            className="text-[#64748b] hover:text-[#f1f5f9] hover:bg-white/[0.05] rounded-lg p-1.5 transition-all duration-150"
            aria-label="Close settings"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* ── Tab navigation — vertical pill list ── */}
        <div className="flex flex-col gap-1 px-3 py-3 bg-[#0a0e1a] border-b border-white/[0.04] shrink-0">
          <div className="grid grid-cols-5 gap-1">
          {TABS.map((tab) => {
            const TabIcon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => { setActiveTab(tab.id); setFeedback(''); }}
                className={
                  'flex flex-col items-center gap-1 px-2 py-2.5 rounded-xl text-[10px] font-semibold ' +
                  'transition-all duration-150 ' +
                  (activeTab === tab.id
                    ? 'bg-blue-600/20 text-blue-400 border border-blue-500/30'
                    : 'text-[#475569] hover:text-[#94a3b8] hover:bg-white/[0.04] border border-transparent')
                }
              >
                <TabIcon className="w-4 h-4 shrink-0" />
                <span className="text-center leading-tight">{tab.label}</span>
              </button>
            );
          })}
          </div>
        </div>

        {/* ── Feedback banner ── */}
        {feedback && (
          <div
            className={
              'mx-4 mt-3 px-3 py-2 rounded-lg text-xs font-medium shrink-0 ' +
              'flex items-center gap-2 ' +
              (feedback.startsWith('SUCCESS:')
                ? 'bg-emerald-500/10 border border-emerald-500/30 text-emerald-400'
                : 'bg-red-500/10 border border-red-500/30 text-red-400')
            }
          >
            {feedback.startsWith('SUCCESS:')
              ? <CheckCircle className="w-4 h-4 shrink-0" />
              : <AlertCircle className="w-4 h-4 shrink-0" />
            }
            <span>{feedback.replace(/^(SUCCESS|ERROR):\s*/, '')}</span>
          </div>
        )}

        {/* ── Scrollable tab content ── */}
        <div className="flex-1 overflow-y-auto px-5 py-4">

          {/* ────────────────── LOGIN REQUESTS ────────────────── */}
          {activeTab === 'login_requests' && (
            <div>
              <h3 className="text-sm font-bold text-[#f1f5f9] mb-3">
                Pending Approvals
                {pendingUsers.length > 0 && (
                  <span className="ml-2 bg-red-500/80 text-white text-xs rounded-full px-2 py-0.5">
                    {pendingUsers.length}
                  </span>
                )}
              </h3>

              {pendingUsers.length === 0 ? (
                <div className="text-center py-10">
                  <CheckCircle className="w-10 h-10 text-emerald-400 mb-3 mx-auto" />
                  <p className="text-sm text-[#475569]">No pending login requests.</p>
                </div>
              ) : (
                <div className="space-y-2">
                  {pendingUsers.map((user) => (
                    <div
                      key={user.id}
                      className="flex items-center justify-between p-3 bg-[#1e293b] rounded-lg border border-white/[0.08] hover:border-blue-500/30 transition-colors duration-150"
                    >
                      <div className="min-w-0">
                        <p className="text-sm font-semibold text-[#f1f5f9] truncate">{user.name}</p>
                        <p className="text-xs text-[#94a3b8] truncate">{user.email}</p>
                        <p className="text-xs text-[#475569] mt-0.5">
                          {user.department || '—'} · requested <span className="text-[#94a3b8]">{user.role || 'Cashier'}</span>
                        </p>
                        {user.created_at && (
                          <p className="text-xs text-[#475569] mt-0.5">
                            {new Date(user.created_at).toLocaleDateString()}
                          </p>
                        )}
                      </div>
                      <div className="shrink-0 ml-3 flex flex-col gap-1.5 items-stretch">
                        <select
                          value={roleSel[user.id] || 'Cashier'}
                          onChange={(e) => setRoleSel((prev) => ({ ...prev, [user.id]: e.target.value }))}
                          className="bg-[#0f172a] text-[#f1f5f9] text-xs rounded-md border border-white/[0.12] px-2 py-1"
                        >
                          {ROLE_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                        </select>
                        <button
                          onClick={() => handleApprove(user.id)}
                          className="px-3 py-1.5 bg-[#10b981] hover:bg-[#059669] text-white text-xs font-bold rounded-lg transition-colors duration-150"
                        >
                          Approve
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* ── Active Users ── */}
              <h3 className="text-sm font-bold text-[#f1f5f9] mt-6 mb-3">Active Users</h3>
              {activeUsers.length === 0 ? (
                <p className="text-sm text-[#475569]">No active users yet.</p>
              ) : (
                <div className="space-y-2">
                  {activeUsers.map((u) => {
                    const isSelf = String(u.id) === String(currentUser?.id || currentUser?.user_id);
                    return (
                      <div
                        key={u.id}
                        className="flex items-center justify-between p-3 bg-[#1e293b] rounded-lg border border-white/[0.08]"
                      >
                        <div className="min-w-0">
                          <p className="text-sm font-semibold text-[#f1f5f9] truncate">
                            {u.name}{isSelf && <span className="text-[#475569] font-normal"> (you)</span>}
                          </p>
                          <p className="text-xs text-[#94a3b8] truncate">{u.email}</p>
                          <p className="text-xs text-[#475569] mt-0.5">
                            {u.department || '—'}
                            {u.created_at && ` · ${new Date(u.created_at).toLocaleDateString()}`}
                          </p>
                        </div>
                        <select
                          value={u.role || 'Cashier'}
                          disabled={isSelf}
                          onChange={(e) => handleChangeRole(u.id, e.target.value, u.name, u.role || 'Cashier')}
                          className="shrink-0 ml-3 bg-[#0f172a] text-[#f1f5f9] text-xs rounded-md border border-white/[0.12] px-2 py-1 disabled:opacity-50 disabled:cursor-not-allowed"
                          title={isSelf ? 'You cannot change your own role' : 'Change role'}
                        >
                          {ROLE_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                        </select>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* ────────────────── APPROVED LEAVES ────────────────── */}
          {activeTab === 'leaves' && (
            <div>
              <h3 className="text-sm font-bold text-[#f1f5f9] mb-3">Currently On Leave</h3>

              {approvedLeaves.length === 0 ? (
                <div className="text-center py-10">
                  <Building2 className="w-10 h-10 text-[#475569] mb-3 mx-auto" />
                  <p className="text-sm text-[#475569]">All employees are present today.</p>
                </div>
              ) : (
                <div className="space-y-2">
                  {approvedLeaves.map((leave, i) => (
                    <div
                      key={i}
                      className="p-3 bg-[#1e293b] rounded-lg border border-white/[0.08]"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <p className="text-sm font-semibold text-[#f1f5f9] truncate">
                            {leave.employee_name}
                          </p>
                          <p className="text-xs text-[#94a3b8] mt-0.5 flex items-center gap-1">
                            <CalendarDays className="w-3.5 h-3.5 shrink-0" />
                            {leave.start_date} → {leave.end_date}
                          </p>
                          {leave.reason !== '—' && (
                            <p className="text-xs text-[#475569] mt-0.5 italic">
                              &ldquo;{leave.reason}&rdquo;
                            </p>
                          )}
                        </div>
                        <div className="text-right shrink-0">
                          <span
                            className={
                              'text-xs font-bold px-2 py-0.5 rounded-full ' +
                              (leave.is_paid_leave
                                ? 'bg-emerald-500/20 text-emerald-400'
                                : 'bg-red-500/20 text-red-400')
                            }
                          >
                            {leave.is_paid_leave ? 'Paid' : 'Unpaid'}
                          </span>
                          <p className="text-xs text-[#f59e0b] font-semibold mt-1">
                            {leave.days_remaining}d left
                          </p>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* ────────────────── UPDATE PROFILE ────────────────── */}
          {activeTab === 'profile' && (
            <div className="space-y-4">
              <h3 className="text-sm font-bold text-[#f1f5f9]">Update Profile</h3>

              <div>
                <label className={labelCls}>Full Name</label>
                <input
                  type="text"
                  className={inputCls}
                  value={profileForm.name}
                  onChange={(e) => setProfileForm((p) => ({ ...p, name: e.target.value }))}
                  placeholder="Your full name"
                />
              </div>

              <div>
                <label className={labelCls}>Email Address</label>
                <input
                  type="email"
                  className={inputCls}
                  value={profileForm.email}
                  onChange={(e) => setProfileForm((p) => ({ ...p, email: e.target.value }))}
                  placeholder="your@email.com"
                />
              </div>

              <button onClick={handleProfileSave} disabled={loading} className={btnPrimary}>
                {loading ? 'Saving…' : 'Save Profile'}
              </button>
            </div>
          )}

          {/* ────────────────── CHANGE PASSWORD ────────────────── */}
          {activeTab === 'password' && (
            <div className="space-y-4">
              <h3 className="text-sm font-bold text-[#f1f5f9]">Change Password</h3>

              <div>
                <label className={labelCls}>Current Password</label>
                <input
                  type="password"
                  className={inputCls}
                  value={passwordForm.current_password}
                  onChange={(e) => setPasswordForm((p) => ({ ...p, current_password: e.target.value }))}
                  placeholder="Enter current password"
                />
              </div>

              <div>
                <label className={labelCls}>New Password</label>
                <input
                  type="password"
                  className={inputCls}
                  value={passwordForm.new_password}
                  onChange={(e) => setPasswordForm((p) => ({ ...p, new_password: e.target.value }))}
                  placeholder="Min 8 characters"
                />
              </div>

              <div>
                <label className={labelCls}>Confirm New Password</label>
                <input
                  type="password"
                  className={inputCls}
                  value={passwordForm.confirm_password}
                  onChange={(e) => setPasswordForm((p) => ({ ...p, confirm_password: e.target.value }))}
                  placeholder="Re-enter new password"
                />
              </div>

              {passwordForm.new_password && passwordForm.confirm_password && (
                <p
                  className={
                    'text-xs font-medium ' +
                    (passwordForm.new_password === passwordForm.confirm_password
                      ? 'text-emerald-400'
                      : 'text-red-400')
                  }
                >
                  {passwordForm.new_password === passwordForm.confirm_password
                    ? '✓ Passwords match'
                    : '✗ Passwords do not match'}
                </p>
              )}

              <button onClick={handlePasswordChange} disabled={loading} className={btnPrimary}>
                {loading ? 'Updating…' : 'Update Password'}
              </button>
            </div>
          )}

          {/* ────────────────── ABOUT ────────────────── */}
          {activeTab === 'about' && (
            <div className="space-y-5">
              <div className="text-center py-4">
                <Brain className="w-10 h-10 text-blue-400 mb-3 mx-auto" />
                <h3 className="text-base font-bold text-[#f1f5f9]">SmartBiz AI</h3>
                <p className="text-xs text-blue-400 font-medium mt-0.5">
                  Enterprise Resource Planning System
                </p>
              </div>

              {/* Replay the onboarding walkthrough */}
              <button
                onClick={handleTakeTour}
                className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-bold text-white transition-colors duration-150"
                style={{ background: '#534AB7' }}
              >
                <Sparkles className="w-4 h-4" />
                Take the product tour
              </button>

              <p className="text-xs text-[#94a3b8] leading-relaxed">
                The purpose of this project proposal is to present the idea of SmartBiz AI,
                an ERP system specially designed for small and medium enterprises (SMEs). ERP
                systems are used to manage different business processes such as sales, inventory,
                finance, and human resources. Large companies use advanced ERP solutions like SAP
                or Oracle, but these systems are very costly and difficult for small businesses
                to manage. Most SMEs cannot afford such solutions and therefore depend on manual
                work, registers, or spreadsheets. This leads to problems such as errors in
                records, lack of proper reports, and time wastage. SmartBiz AI is planned to
                solve these problems. It will provide the main ERP modules like Inventory,
                Finance, HR, and Sales on a single platform. The system will also have an AI
                assistant that allows users to interact using natural language. For example,
                instead of going through menus, a user can ask a simple question and get a
                quick answer. Another important part of the project is that it will support
                smart document processing, business insights, and multiple languages. This
                will make the system more practical and useful for a wide range of users.
                Overall, the project aims to build an affordable and intelligent ERP system
                that will improve the way SMEs manage their daily operations.
              </p>

              {/* ── Core Team ── */}
              <div>
                <h4 className="text-xs font-bold text-[#64748b] uppercase tracking-wider mb-2">
                  Core Team
                </h4>
                <div className="space-y-2">
                  {TEAM_MEMBERS.map((member, i) => (
                    <div
                      key={i}
                      className="flex items-center gap-3 p-2.5 bg-[#1e293b] rounded-lg border border-white/[0.08]"
                    >
                      <div className="w-8 h-8 rounded-full bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center text-white font-bold text-xs shrink-0">
                        {member.name.charAt(0)}
                      </div>
                      <div>
                        <p className="text-xs font-semibold text-[#f1f5f9]">{member.name}</p>
                        <p className="text-xs text-[#94a3b8]">{member.role}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* ── Academic Supervisor — visually distinct prominent card ── */}
              <div className="p-4 bg-gradient-to-br from-blue-500/10 to-purple-500/10 rounded-xl border-2 border-blue-500/30">
                <div className="flex items-center gap-2 mb-3">
                  <GraduationCap className="w-4 h-4 text-blue-400 shrink-0" />
                  <p className="text-xs font-bold text-blue-400 uppercase tracking-wider">
                    Academic Supervisor
                  </p>
                </div>
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 rounded-full bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center text-white font-bold text-base shrink-0 shadow-[0_0_20px_rgba(59,130,246,0.3)]">
                    GL
                  </div>
                  <div>
                    <p className="text-sm font-extrabold text-[#f1f5f9]">{SUPERVISOR.name}</p>
                    <p className="text-xs text-blue-400 font-semibold mt-0.5">{SUPERVISOR.title}</p>
                    <p className="text-xs text-[#475569] mt-0.5">COMSATS University Islamabad</p>
                  </div>
                </div>
              </div>

              <p className="text-center text-xs text-[#475569] pb-2">
                v2.0.0 — Phase 2: Sales &amp; Finance Module
              </p>
            </div>
          )}

        </div>
        {/* ── End scrollable content ── */}

      </div>
      {/* ── End sidebar drawer ── */}
    </>
  );
}
