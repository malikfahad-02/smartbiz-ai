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
  HiOutlineArrowRightOnRectangle,
  HiOutlineClipboardDocumentCheck,
  HiOutlineWrenchScrewdriver,
  HiOutlineBeaker,
  HiOutlineTruck,
} from 'react-icons/hi2';
import useAuthStore from '@/stores/authStore';
import './Sidebar.css';

const navItems = [
  { path: '/', label: 'Dashboard', icon: HiOutlineHome },
  { path: '/receipts', label: 'Receipt Scanner', icon: HiOutlineDocumentText },
  { path: '/chat', label: 'Chat Assistant', icon: HiOutlineChatBubbleLeftRight },
  { divider: true, label: 'ERP Modules' },
  { path: '/raw-materials', label: 'Raw Materials', icon: HiOutlineBeaker },
  { path: '/supply-chain', label: 'Supply Chain', icon: HiOutlineTruck },
  { path: '/production', label: 'Production', icon: HiOutlineWrenchScrewdriver },
  { path: '/inventory', label: 'Inventory', icon: HiOutlineCube },
  { path: '/sales', label: 'Sales', icon: HiOutlineShoppingCart },
  { path: '/finance', label: 'Finance', icon: HiOutlineBanknotes },
  { path: '/hr', label: 'HR', icon: HiOutlineUsers },
  { path: '/attendance', label: 'Attendance', icon: HiOutlineClipboardDocumentCheck },
  { path: '/customers', label: 'Customers', icon: HiOutlineUserGroup },
];

export default function Sidebar({ collapsed, onToggle }) {
  const logout = useAuthStore((s) => s.logout);
  const location = useLocation();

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
          if (item.divider) {
            return !collapsed ? (
              <div key={index} className="sidebar-divider">
                <span>{item.label}</span>
              </div>
            ) : (
              <div key={index} className="sidebar-divider-dot" />
            );
          }

          const Icon = item.icon;
          const isActive = location.pathname === item.path ||
            (item.path !== '/' && location.pathname.startsWith(item.path));

          return (
            <NavLink
              key={item.path}
              to={item.path}
              className={`sidebar-link ${isActive ? 'active' : ''}`}
              title={collapsed ? item.label : ''}
            >
              <div className="sidebar-link-indicator" />
              <Icon className="sidebar-link-icon" />
              {!collapsed && <span className="sidebar-link-label">{item.label}</span>}
            </NavLink>
          );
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
