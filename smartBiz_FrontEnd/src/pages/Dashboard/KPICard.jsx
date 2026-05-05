import { HiOutlineArrowTrendingUp, HiOutlineArrowTrendingDown, HiMinus } from 'react-icons/hi2';
import './KPICard.css';

const colorMap = {
  blue: { bg: 'rgba(59, 130, 246, 0.1)', border: 'rgba(59, 130, 246, 0.3)', icon: '#60a5fa' },
  green: { bg: 'rgba(16, 185, 129, 0.1)', border: 'rgba(16, 185, 129, 0.3)', icon: '#34d399' },
  purple: { bg: 'rgba(139, 92, 246, 0.1)', border: 'rgba(139, 92, 246, 0.3)', icon: '#a78bfa' },
  amber: { bg: 'rgba(245, 158, 11, 0.1)', border: 'rgba(245, 158, 11, 0.3)', icon: '#fbbf24' },
};

export default function KPICard({ title, value, change, trend, icon: Icon, color = 'blue' }) {
  const colors = colorMap[color];

  return (
    <div className="kpi-card card" style={{ borderColor: colors.border }}>
      <div className="kpi-header">
        <div className="kpi-icon-wrap" style={{ background: colors.bg }}>
          <Icon style={{ color: colors.icon }} />
        </div>
        {trend !== 'neutral' && (
          <div className={`kpi-trend kpi-trend-${trend}`}>
            {trend === 'up' ? <HiOutlineArrowTrendingUp /> : <HiOutlineArrowTrendingDown />}
            <span>{change}</span>
          </div>
        )}
        {trend === 'neutral' && (
          <div className="kpi-trend kpi-trend-neutral">
            <HiMinus />
            <span>{change}</span>
          </div>
        )}
      </div>
      <div className="kpi-value">{value}</div>
      <div className="kpi-label">{title}</div>
    </div>
  );
}
