import { useState } from 'react';
import { Navigate, Link } from 'react-router-dom';
import { HiOutlineEnvelope, HiOutlineLockClosed, HiOutlineEye, HiOutlineEyeSlash } from 'react-icons/hi2';
import useAuthStore from '@/stores/authStore';
import Button from '@/components/UI/Button';
import './LoginPage.css';

export default function LoginPage() {
  const { isAuthenticated, login, isLoading, error } = useAuthStore();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);

  if (isAuthenticated) {
    return <Navigate to="/app" replace />;
  }

  const handleSubmit = async (e) => {
    e.preventDefault();
    await login(email || 'admin@smartbiz.ai', password || 'admin');
  };

  return (
    <div className="login-page">
      {/* Animated background */}
      <div className="login-bg">
        <div className="login-orb login-orb-1" />
        <div className="login-orb login-orb-2" />
        <div className="login-orb login-orb-3" />
        <div className="login-grid" />
      </div>

      <div className="login-container">
        <div className="login-card glass">
          {/* Logo */}
          <div className="login-header">
            <div className="login-logo">
              <img src="/logo.png" alt="SmartBiz AI" style={{ width: "56px", height: "56px", objectFit: "cover", borderRadius: "12px" }} />
            </div>
            <h1 className="login-title">
              Smart<span className="gradient-text">Biz</span> AI
            </h1>
            <p className="login-subtitle">Receipt-to-ERP Intelligence Platform</p>
          </div>

          {/* Form */}
          <form className="login-form" onSubmit={handleSubmit}>
            <div className="login-input-group">
              <label className="input-label" htmlFor="login-email">Email Address</label>
              <div className="login-input-wrapper">
                <HiOutlineEnvelope className="login-input-icon" />
                <input
                  id="login-email"
                  type="email"
                  className="input login-input"
                  placeholder="admin@smartbiz.ai"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
            </div>

            <div className="login-input-group">
              <label className="input-label" htmlFor="login-password">Password</label>
              <div className="login-input-wrapper">
                <HiOutlineLockClosed className="login-input-icon" />
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  className="input login-input"
                  placeholder="Enter password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  className="login-eye-btn"
                  onClick={() => setShowPassword(!showPassword)}
                >
                  {showPassword ? <HiOutlineEyeSlash /> : <HiOutlineEye />}
                </button>
              </div>
            </div>

            {error && <p className="login-error">{error}</p>}

            <Button
              type="submit"
              variant="primary"
              size="lg"
              fullWidth
              loading={isLoading}
            >
              Sign In
            </Button>

            <p className="login-hint">
              Don't have an account?{' '}
              <Link to="/signup" style={{ color: 'var(--accent-blue)', fontWeight: 600, textDecoration: 'none' }}>Sign Up</Link>
            </p>
          </form>


        </div>
      </div>
    </div>
  );
}
