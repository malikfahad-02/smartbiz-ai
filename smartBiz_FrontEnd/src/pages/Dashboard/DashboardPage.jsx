import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { HiOutlineCube, HiOutlineShoppingCart, HiOutlineBanknotes, HiOutlineUsers } from 'react-icons/hi2';
import { ScanLine, MessageSquare, PackagePlus } from 'lucide-react';
import Button from '@/components/UI/Button';
import KPICard from './KPICard';
import ActivityFeed from './ActivityFeed';
import TopProductsChart from './TopProductsChart';
import OnboardingModal from '@/components/OnboardingModal';
import useAuthStore from '@/stores/authStore';
import { getDashboardStats } from '@/services/api';
import './DashboardPage.css';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload?.length) {
    return (
      <div className="chart-tooltip glass">
        <p className="chart-tooltip-label">{label}</p>
        {payload.map((entry, i) => (
          <p key={i} className="chart-tooltip-value" style={{ color: entry.color }}>
            {entry.name}: {typeof entry.value === 'number' ? `Rp ${entry.value.toLocaleString()}` : entry.value}
          </p>
        ))}
      </div>
    );
  }
  return null;
};

function formatRp(num) {
  if (num >= 1_000_000) return `Rp ${(num / 1_000_000).toFixed(1)}M`;
  if (num >= 1_000) return `Rp ${(num / 1_000).toFixed(0)}k`;
  return `Rp ${num}`;
}

export default function DashboardPage() {
  const navigate = useNavigate();
  const user = useAuthStore((s) => s.user);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [showOnboarding, setShowOnboarding] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      const res = await getDashboardStats();
      if (!cancelled && res.success) setStats(res.data);
      setLoading(false);
    }
    load();
    return () => { cancelled = true; };
  }, []);

  // First-login onboarding: show once per user_id (tracked in localStorage).
  // 800ms delay so the dashboard paints first.
  const userId = user?.id ?? user?.user_id;
  useEffect(() => {
    if (!userId) return;
    const key = `smartbiz_onboarding_done_${userId}`;
    if (!localStorage.getItem(key)) {
      const timer = setTimeout(() => setShowOnboarding(true), 800);
      return () => clearTimeout(timer);
    }
  }, [userId]);

  // "Take the tour again" (from Settings) clears the key and dispatches this
  // event; show the modal immediately when already on the dashboard.
  useEffect(() => {
    const onStartTour = () => setShowOnboarding(true);
    window.addEventListener('smartbiz:start-tour', onStartTour);
    return () => window.removeEventListener('smartbiz:start-tour', onStartTour);
  }, []);

  const handleOnboardingClose = () => {
    setShowOnboarding(false);
    if (userId) localStorage.setItem(`smartbiz_onboarding_done_${userId}`, 'true');
  };

  if (loading) {
    return <div className="dashboard fade-in"><p style={{textAlign:'center',padding:'4rem',color:'var(--text-muted)'}}>Loading dashboard...</p></div>;
  }

  const kpis = stats ? [
    { title: 'Inventory Items', value: String(stats.kpis.inventory_count), change: '', trend: 'neutral', icon: HiOutlineCube, color: 'blue' },
    { title: 'Sales Today', value: String(stats.kpis.sales_today), change: '', trend: 'neutral', icon: HiOutlineShoppingCart, color: 'green' },
    { title: 'Revenue (MTD)', value: formatRp(stats.kpis.revenue_mtd), change: '', trend: 'up', icon: HiOutlineBanknotes, color: 'purple' },
    { title: 'Active Employees', value: String(stats.kpis.employee_count), change: '', trend: 'neutral', icon: HiOutlineUsers, color: 'amber' },
  ] : [];

  const salesTrend = stats?.sales_trend || [];
  const topInventory = stats?.top_inventory || [];
  const expenseCategories = stats?.expense_categories || [];
  const activities = stats?.activities || [];

  return (
    <div className="dashboard fade-in">
      {/* KPI Cards */}
      <div className="dashboard-kpis">
        {kpis.map((kpi) => (
          <KPICard key={kpi.title} {...kpi} />
        ))}
      </div>

      {/* Quick Actions */}
      <div className="dashboard-actions">
        <Button variant="primary" onClick={() => navigate('/receipts')}>
          <span className="flex items-center gap-2"><ScanLine className="w-4 h-4" /> Scan Receipt</span>
        </Button>
        <Button variant="secondary" onClick={() => navigate('/chat')}>
          <span className="flex items-center gap-2"><MessageSquare className="w-4 h-4" /> Chat Assistant</span>
        </Button>
        <Button variant="secondary" onClick={() => navigate('/inventory')}>
          <span className="flex items-center gap-2"><PackagePlus className="w-4 h-4" /> Manage Inventory</span>
        </Button>
      </div>

      {/* Charts Row */}
      <div className="dashboard-charts">
        {/* Sales Trend */}
        <div className="dashboard-chart-card card-static">
          <h3 className="chart-title">Sales Trend (7 Days)</h3>
          <div className="chart-container">
            {salesTrend.length > 0 ? (
              <ResponsiveContainer width="100%" height={260}>
                <AreaChart data={salesTrend}>
                  <defs>
                    <linearGradient id="salesGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#3b82f6" stopOpacity={0.3} />
                      <stop offset="100%" stopColor="#3b82f6" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="date" stroke="#64748b" fontSize={12} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={12} tickLine={false} tickFormatter={(v) => `${(v / 1000)}k`} />
                  <Tooltip content={<CustomTooltip />} />
                  <Area type="monotone" dataKey="sales" stroke="#3b82f6" fill="url(#salesGradient)" strokeWidth={2} name="Sales" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <p style={{textAlign:'center',padding:'3rem',color:'var(--text-muted)'}}>No sales data in the last 7 days</p>
            )}
          </div>
        </div>

        {/* Inventory Levels */}
        <div className="dashboard-chart-card card-static">
          <h3 className="chart-title">Inventory Levels (Top 8)</h3>
          <div className="chart-container">
            {topInventory.length > 0 ? (
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={topInventory} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={false} />
                  <XAxis type="number" stroke="#64748b" fontSize={12} tickLine={false} />
                  <YAxis dataKey="name" type="category" stroke="#64748b" fontSize={11} tickLine={false} width={120} />
                  <Tooltip content={<CustomTooltip />} />
                  <Bar dataKey="quantity" fill="#8b5cf6" radius={[0, 4, 4, 0]} name="Quantity" />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p style={{textAlign:'center',padding:'3rem',color:'var(--text-muted)'}}>No inventory data</p>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Row */}
      <div className="dashboard-bottom">
        {/* Expense Breakdown */}
        <div className="dashboard-chart-card card-static">
          <h3 className="chart-title">Expense Breakdown</h3>
          <div className="chart-container pie-container">
            {expenseCategories.length > 0 ? (
              <>
                <ResponsiveContainer width="100%" height={240}>
                  <PieChart>
                    <Pie
                      data={expenseCategories}
                      cx="50%"
                      cy="50%"
                      innerRadius={60}
                      outerRadius={95}
                      paddingAngle={3}
                      dataKey="value"
                    >
                      {expenseCategories.map((entry, index) => (
                        <Cell key={index} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip content={<CustomTooltip />} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="pie-legend">
                  {expenseCategories.map((cat) => (
                    <div key={cat.name} className="pie-legend-item">
                      <span className="pie-legend-dot" style={{ background: cat.color }} />
                      <span className="pie-legend-label">{cat.name}</span>
                      <span className="pie-legend-value">Rp {(cat.value / 1000).toFixed(0)}k</span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p style={{textAlign:'center',padding:'3rem',color:'var(--text-muted)'}}>No expense data</p>
            )}
          </div>
        </div>

        {/* Top Products Chart */}
        <TopProductsChart limit={10} />
      </div>

      {/* Activity Feed */}
      <div className="dashboard-chart-card card-static">
        <h3 className="chart-title">Recent Activity</h3>
        <ActivityFeed activities={activities} />
      </div>

      {showOnboarding && <OnboardingModal onClose={handleOnboardingClose} />}
    </div>
  );
}
