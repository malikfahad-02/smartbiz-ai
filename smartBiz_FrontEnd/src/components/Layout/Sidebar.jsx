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
import useAuthStore from '@/stores/authStore';
import './Sidebar.css';

const navItems = [
  { path: '/', label: 'Dashboard', icon: HiOutlineHome },
  { path: '/receipts', label: 'Receipt Scanner', icon: HiOutlineDocumentText },
  { path: '/chat', label: 'Chat Assistant', icon: HiOutlineChatBubbleLeftRight },
  { divider: true, label: 'ERP Modules' },
  {
    group: 'inventories',
    label: 'Inventories',
    icon: HiOutlineCube,
    children: [
      { path: '/inventory', label: 'Inventory', icon: HiOutlineCube },
      { path: '/raw-materials', label: 'Raw Materials', icon: HiOutlineBeaker },
    ],
  },
  { path: '/supply-chain', label: 'Supply Chain', icon: HiOutlineTruck },
  { path: '/production', label: 'Production', icon: HiOutlineWrenchScrewdriver },
  { path: '/sales', label: 'Sales', icon: HiOutlineShoppingCart },
  {
    group: 'hr',
    label: 'HR',
    icon: HiOutlineUsers,
    children: [
      { path: '/hr', label: 'Employees', icon: HiOutlineUsers },
      { path: '/attendance', label: 'Attendance', icon: HiOutlineClipboardDocumentCheck },
    ],
  },
  { path: '/finance', label: 'Finance', icon: HiOutlineBanknotes },
  { path: '/customers', label: 'Customers', icon: HiOutlineUserGroup },
  {
    group: 'admin',
    label: 'Admin',
    icon: HiOutlineShieldCheck,
    adminOnly: true,
    children: [
      { path: '/audit-log', label: 'Audit Log', icon: HiOutlineShieldCheck },
    ],
  },
];

export default function Sidebar({ collapsed, onToggle }) {
  const logout = useAuthStore((s) => s.logout);
  const user = useAuthStore((s) => s.user);
  const isAdmin = user?.role === 'Admin';
  const location = useLocation();

  // Groups default to expanded on load.
  const [inventoriesOpen, setInventoriesOpen] = useState(true);
  const [hrOpen, setHrOpen] = useState(true);
  const [adminOpen, setAdminOpen] = useState(true);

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
          // Admin-only entries (e.g. the Audit Log group) are hidden for non-admins.
          if (item.adminOnly && !isAdmin) return null;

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
            // Collapsed rail has no room for a header + chevron — show the
            // group's children as plain icon links instead.
            if (collapsed) {
              return item.children.map((child) => renderLeaf(child));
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
                {open && item.children.map((child) => renderLeaf(child, 'sidebar-sublink'))}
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
