import {
  HiOutlineDocumentText,
  HiOutlineCube,
  HiOutlineShoppingCart,
  HiOutlineBanknotes,
  HiOutlineChatBubbleLeftRight,
  HiOutlineUsers,
} from 'react-icons/hi2';
import './ActivityFeed.css';

const iconMap = {
  receipt: HiOutlineDocumentText,
  inventory: HiOutlineCube,
  sale: HiOutlineShoppingCart,
  finance: HiOutlineBanknotes,
  chat: HiOutlineChatBubbleLeftRight,
  hr: HiOutlineUsers,
};

const statusColors = {
  success: 'var(--color-success)',
  warning: 'var(--color-warning)',
  error: 'var(--color-error)',
  info: 'var(--accent-blue)',
};

function formatTime(timestamp) {
  const date = new Date(timestamp);
  const now = new Date();
  const diff = now - date;
  const hours = Math.floor(diff / 3600000);
  if (hours < 1) return 'Just now';
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}

export default function ActivityFeed({ activities = [] }) {
  return (
    <div className="activity-feed">
      {activities.map((activity) => {
        const Icon = iconMap[activity.type] || HiOutlineCube;
        return (
          <div key={activity.id} className="activity-item">
            <div className="activity-icon-wrap" style={{ borderColor: statusColors[activity.status] }}>
              <Icon style={{ color: statusColors[activity.status] }} />
            </div>
            <div className="activity-content">
              <p className="activity-desc">{activity.description}</p>
              <span className="activity-time">{formatTime(activity.timestamp)}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
