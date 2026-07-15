import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import useAuthStore from '@/stores/authStore';
import Layout from '@/components/Layout/Layout';
import LandingPage from '@/pages/LandingPage';
import LoginPage from '@/pages/Auth/LoginPage';
import SignUpPage from '@/pages/Auth/SignUpPage';
import DashboardPage from '@/pages/Dashboard/DashboardPage';
import ReceiptsPage from '@/pages/Receipts/ReceiptsPage';
import ChatPage from '@/pages/Chat/ChatPage';
import ModulePage from '@/pages/Modules/ModulePage';
import AttendancePage from '@/pages/Modules/AttendancePage';
import ProductionPage from '@/pages/Modules/ProductionPage';
import RawMaterialsPage from '@/pages/Modules/RawMaterialsPage';
import SupplyChainPage from '@/pages/Modules/SupplyChainPage';
import AuditLogPage from '@/pages/Modules/AuditLogPage';
import AIDashboardPage from '@/pages/AIDashboard/AIDashboardPage';
import AIFeedbackPage from '@/pages/AIFeedbackPage';
import ExecutiveDashboardPage from '@/pages/ExecutiveDashboardPage';
import ProfitReportPage from '@/pages/ProfitReportPage';
import ErrorBoundary from '@/components/UI/ErrorBoundary';
import './App.css';

function ProtectedRoute({ children }) {
  const isAuthenticated = useAuthStore((s) => s.isAuthenticated);
  if (!isAuthenticated) return <Navigate to="/login" replace />;
  return children;
}

// Resets the boundary on every route change so a crash on /chat
// doesn't prevent /dashboard from loading.
function BoundedLayout() {
  const location = useLocation();
  return (
    <ErrorBoundary key={location.pathname}>
      <Layout />
    </ErrorBoundary>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Toaster
        position="top-right"
        toastOptions={{
          className: 'toast-custom',
          duration: 3000,
        }}
      />
      <Routes>
        {/* Public marketing landing page — no auth wrapper */}
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/signup" element={<SignUpPage />} />
        <Route
          element={
            <ProtectedRoute>
              <BoundedLayout />
            </ProtectedRoute>
          }
        >
          <Route path="/app" element={<DashboardPage />} />
          <Route path="/executive" element={<ExecutiveDashboardPage />} />
          <Route path="/receipts" element={<ReceiptsPage />} />
          <Route path="/chat" element={<ChatPage />} />
          <Route path="/inventory" element={<ModulePage />} />
          <Route path="/sales" element={<ModulePage />} />
          <Route path="/finance" element={<ModulePage />} />
          <Route path="/profit-report" element={<ProfitReportPage />} />
          <Route path="/hr" element={<ModulePage />} />
          <Route path="/attendance" element={<AttendancePage />} />
          <Route path="/production" element={<ProductionPage />} />
          <Route path="/raw-materials" element={<RawMaterialsPage />} />
          <Route path="/supply-chain" element={<SupplyChainPage />} />
          <Route path="/audit-log" element={<AuditLogPage />} />
          <Route path="/admin/ai-feedback" element={<AIFeedbackPage />} />
          <Route path="/customers" element={<ModulePage />} />
          <Route path="/ai-dashboard" element={<AIDashboardPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/app" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
