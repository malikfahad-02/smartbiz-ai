import { useState, useEffect } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  HiOutlineHome,
  HiOutlineDocumentText,
  HiOutlineChatBubbleLeftRight,
  HiOutlineCube,
  HiOutlineShoppingCart,
  HiOutlineBanknotes,
  HiOutlineUsers,
  HiOutlineUserGroup,
  HiOutlineCpuChip,
  HiOutlineChevronLeft,
  HiOutlineChevronRight,
  HiOutlineChevronDown,
  HiOutlineArrowRightOnRectangle,
  HiOutlineClipboardDocumentCheck,
  HiOutlineWrenchScrewdriver,
  HiOutlineBeaker,
  HiOutlineTruck,
  HiOutlineShieldCheck,
} from 'react-icons/hi2';
import { ThumbsDown, BarChart2 } from 'lucide-react';
import useAuthStore from '@/stores/authStore';
import './Sidebar.css';

// Role-based visibility. `roles` omitted ⇒ visible to all roles. These checks are
// a UX nicety only — the backend Depends() is the real security layer.
const ALL_ROLES = ['Admin', 'Manager', 'Cashier', 'Accountant'];

const navItems = [
  { path: '/app', label: 'Dashboard', icon: HiOutlineHome },
  { path: '/executive', label: 'Executive Report', icon: BarChart2, roles: ['Admin', 'Manager', 'Accountant'] },
  { path: '/receipts', label: 'Receipt Scanner', icon: HiOutlineDocumentText, roles: ['Admin', 'Manager', 'Cashier'] },
  { path: '/chat', label: 'Chat Assistant', icon: HiOutlineChatBubbleLeftRight },
  { divider: true, label: 'ERP Modules' },
  {
    group: 'inventories',
    label: 'Inventories',
    icon: HiOutlineCube,
    children: [
      { path: '/inventory', label: 'Inventory', icon: HiOutlineCube },
      { path: '/raw-materials', label: 'Raw Materials', icon: HiOutlineBeaker, roles: ['Admin', 'Manager'] },
    ],
  },
  { path: '/supply-chain', label: 'Supply Chain', icon: HiOutlineTruck, roles: ['Admin', 'Manager', 'Accountant'] },
  { path: '/production', label: 'Production', icon: HiOutlineWrenchScrewdriver, roles: ['Admin', 'Manager'] },
  { path: '/sales', label: 'Sales', icon: HiOutlineShoppingCart },
  {
    group: 'hr',
    label: 'HR',
    icon: HiOutlineUsers,
    roles: ['Admin', 'Manager'],
    children: [
      { path: '/hr', label: 'Employees', icon: HiOutlineUsers, roles: ['Admin', 'Manager'] },
      { path: '/attendance', label: 'Attendance', icon: HiOutlineClipboardDocumentCheck, roles: ['Admin', 'Manager'] },
    ],
  },
  { path: '/finance', label: 'Finance', icon: HiOutlineBanknotes, roles: ['Admin', 'Manager', 'Accountant'] },
  { path: '/profit-report', label: 'Profit Report', icon: BarChart2, roles: ['Admin', 'Accountant'] },
  { path: '/customers', label: 'Customers', icon: HiOutlineUserGroup, roles: ['Admin', 'Manager', 'Cashier'] },
  {
    group: 'admin',
    label: 'Admin',
    icon: HiOutlineShieldCheck,
    roles: ['Admin'],
    children: [
      { path: '/audit-log', label: 'Audit Log', icon: HiOutlineShieldCheck, roles: ['Admin'] },
      { path: '/admin/ai-feedback', label: 'AI Feedback', icon: ThumbsDown, roles: ['Admin'] },
    ],
  },
];

export default function Sidebar({ collapsed, onToggle }) {
  const logout = useAuthStore((s) => s.logout);
  const user = useAuthStore((s) => s.user);
  const role = user?.role;
  const location = useLocation();

  // UX-only visibility check (backend enforces the real access control).
  const canSee = (roles) => !roles || (role && roles.includes(role));

  // Groups default to COLLAPSED on load — they only open when the user clicks the
  // group header (or when the active route lives inside one, see effect below).
  const [inventoriesOpen, setInventoriesOpen] = useState(false);
  const [hrOpen, setHrOpen] = useState(false);
  const [adminOpen, setAdminOpen] = useState(false);

  const openState = { inventories: inventoriesOpen, hr: hrOpen, admin: adminOpen };
  const openSetters = { inventories: setInventoriesOpen, hr: setHrOpen, admin: setAdminOpen };

  // Auto-expand the group that owns the current route (e.g. deep-linking to
  // /raw-materials should reveal the Inventories group).
  useEffect(() => {
    const p = location.pathname;
    if (p === '/inventory' || p === '/raw-materials') setInventoriesOpen(true);
    if (p === '/hr' || p === '/employees' || p === '/attendance') setHrOpen(true);
  }, [location.pathname]);

  const isPathActive = (path) =>
    location.pathname === path ||
    (path !== '/' && location.pathname.startsWith(path));

  // Renders a normal navigable link. `extraClass` lets a group child carry the
  // extra-indent style without inventing a new active/hover treatment.
  const renderLeaf = (item, extraClass = '') => {
    const Icon = item.icon;
    const isActive = isPathActive(item.path);
    return (
      <NavLink
        key={item.path}
        to={item.path}
        className={`sidebar-link ${extraClass} ${isActive ? 'active' : ''}`.trim()}
        title={collapsed ? item.label : ''}
      >
        <div className="sidebar-link-indicator" />
        <Icon className="sidebar-link-icon" />
        {!collapsed && <span className="sidebar-link-label">{item.label}</span>}
      </NavLink>
    );
  };

  return (
    <aside className={`sidebar ${collapsed ? 'sidebar-collapsed' : ''}`}>
      {/* Logo */}
      <div className="sidebar-logo">
        <div className="sidebar-logo-icon">
          <img src="/logo.png" alt="SmartBiz AI" className="sidebar-logo-img" />
        </div>
        {!collapsed && (
          <div className="sidebar-logo-text">
            <span className="logo-name">SmartBiz</span>
            <span className="logo-tag">AI</span>
          </div>
        )}
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav">
        {navItems.map((item, index) => {
          // Hide entries the current role cannot access (UX only).
          if (!item.divider && !canSee(item.roles)) return null;

          if (item.divider) {
            return !collapsed ? (
              <div key={index} className="sidebar-divider">
                <span>{item.label}</span>
              </div>
            ) : (
              <div key={index} className="sidebar-divider-dot" />
            );
          }

          if (item.group) {
            // Only the children this role may see.
            const visibleChildren = item.children.filter((child) => canSee(child.roles));
            if (visibleChildren.length === 0) return null;

            // Collapsed rail has no room for a header + chevron — show the
            // group's children as plain icon links instead.
            if (collapsed) {
              return visibleChildren.map((child) => renderLeaf(child));
            }

            const open = openState[item.group];
            const Icon = item.icon;
            const Chevron = open ? HiOutlineChevronDown : HiOutlineChevronRight;
            return (
              <div key={item.group} className="sidebar-group">
                <button
                  type="button"
                  className="sidebar-link sidebar-group-header"
                  onClick={() => openSetters[item.group]((v) => !v)}
                  aria-expanded={open}
                >
                  <Icon className="sidebar-link-icon" />
                  <span className="sidebar-link-label">{item.label}</span>
                  <Chevron className="sidebar-group-chevron" />
                </button>
                {open && visibleChildren.map((child) => renderLeaf(child, 'sidebar-sublink'))}
              </div>
            );
          }

          return renderLeaf(item);
        })}
      </nav>

      {/* Footer */}
      <div className="sidebar-footer">
        <button className="sidebar-link sidebar-logout" onClick={logout} title="Logout">
          <HiOutlineArrowRightOnRectangle className="sidebar-link-icon" />
          {!collapsed && <span className="sidebar-link-label">Logout</span>}
        </button>

        <button className="sidebar-toggle" onClick={onToggle}>
          {collapsed ? <HiOutlineChevronRight /> : <HiOutlineChevronLeft />}
        </button>
      </div>
    </aside>
  );
}
