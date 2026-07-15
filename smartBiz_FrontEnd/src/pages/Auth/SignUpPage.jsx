import { useState } from 'react';
import { Link, Navigate } from 'react-router-dom';
import toast from 'react-hot-toast';
import {
  HiOutlineUser,
  HiOutlineEnvelope,
  HiOutlineLockClosed,
  HiOutlinePhone,
  HiOutlineEye,
  HiOutlineEyeSlash,
  HiOutlineCheckCircle,
  HiOutlineXCircle,
} from 'react-icons/hi2';
import useAuthStore from '@/stores/authStore';
import { signupUser } from '@/services/api';
import Button from '@/components/UI/Button';
import './LoginPage.css';
import './SignUpPage.css';

const COUNTRY_CODES = [
  { code: '+92', flag: '🇵🇰', name: 'Pakistan' },
  { code: '+1',  flag: '🇺🇸', name: 'USA / Canada' },
  { code: '+44', flag: '🇬🇧', name: 'UK' },
  { code: '+91', flag: '🇮🇳', name: 'India' },
  { code: '+971', flag: '🇦🇪', name: 'UAE' },
  { code: '+966', flag: '🇸🇦', name: 'Saudi Arabia' },
  { code: '+974', flag: '🇶🇦', name: 'Qatar' },
  { code: '+965', flag: '🇰🇼', name: 'Kuwait' },
  { code: '+968', flag: '🇴🇲', name: 'Oman' },
  { code: '+973', flag: '🇧🇭', name: 'Bahrain' },
  { code: '+880', flag: '🇧🇩', name: 'Bangladesh' },
  { code: '+94',  flag: '🇱🇰', name: 'Sri Lanka' },
  { code: '+60',  flag: '🇲🇾', name: 'Malaysia' },
  { code: '+65',  flag: '🇸🇬', name: 'Singapore' },
  { code: '+86',  flag: '🇨🇳', name: 'China' },
  { code: '+81',  flag: '🇯🇵', name: 'Japan' },
  { code: '+49',  flag: '🇩🇪', name: 'Germany' },
  { code: '+33',  flag: '🇫🇷', name: 'France' },
  { code: '+61',  flag: '🇦🇺', name: 'Australia' },
  { code: '+55',  flag: '🇧🇷', name: 'Brazil' },
];

const DEPARTMENTS = ['HR', 'Finance', 'Inventory', 'Sales'];

// "Admin" is intentionally NOT selectable — it is assigned by an existing Admin
// (or auto-granted to the very first user). The chosen role is a request the
// approving Admin can override.
const ROLES = [
  { value: 'Cashier', label: 'Cashier / Sales Staff' },
  { value: 'Manager', label: 'Manager / Operations' },
  { value: 'Accountant', label: 'Accountant / Finance' },
];

const PASSWORD_RULES = [
  { label: 'Minimum 8 characters', test: (pw) => pw.length >= 8 },
  { label: 'At least 1 capital letter', test: (pw) => /[A-Z]/.test(pw) },
  { label: 'At least 1 number', test: (pw) => /[0-9]/.test(pw) },
  { label: 'At least 1 special character', test: (pw) => /[!@#$%^&*(),.?":{}|<>]/.test(pw) },
];

export default function SignUpPage() {
  const isAuthenticated = useAuthStore((s) => s.isAuthenticated);

  const [form, setForm] = useState({
    name: '',
    contact_number: '',
    email: '',
    password: '',
    confirmPassword: '',
    department: '',
    role: 'Cashier',
  });
  const [countryCode, setCountryCode] = useState('+92');
  const [codeOpen, setCodeOpen] = useState(false);
  const [showPw, setShowPw] = useState(false);
  const [showCpw, setShowCpw] = useState(false);
  const [loading, setLoading] = useState(false);

  if (isAuthenticated) return <Navigate to="/app" replace />;

  const set = (field) => (e) => setForm((prev) => ({ ...prev, [field]: e.target.value }));

  const allRulesPass = PASSWORD_RULES.every((r) => r.test(form.password));
  const passwordsMatch = form.password === form.confirmPassword && form.confirmPassword.length > 0;
  const canSubmit = form.name && form.email && form.department && allRulesPass && passwordsMatch;

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!canSubmit) return;

    setLoading(true);
    const res = await signupUser({
      name: form.name,
      contact_number: form.contact_number ? `${countryCode}${form.contact_number}` : '',
      email: form.email,
      password: form.password,
      department: form.department,
      role: form.role,
    });
    setLoading(false);

    if (res.success) {
      toast.success(res.data.message, { duration: 5000 });
      setForm({ name: '', contact_number: '', email: '', password: '', confirmPassword: '', department: '', role: 'Cashier' });
    } else {
      toast.error(res.error || 'Sign up failed.');
    }
  };

  return (
    <div className="login-page">
      <div className="login-bg">
        <div className="login-orb login-orb-1" />
        <div className="login-orb login-orb-2" />
        <div className="login-orb login-orb-3" />
        <div className="login-grid" />
      </div>

      <div className="signup-container">
        <div className="login-card glass">
          <div className="login-header">
            <div className="login-logo"><img src="/logo.png" alt="SmartBiz AI" style={{ width: "56px", height: "56px", objectFit: "cover", borderRadius: "12px" }} /></div>
            <h1 className="login-title">Create <span className="gradient-text">Account</span></h1>
            <p className="login-subtitle">Join SmartBiz AI &#8212; your ERP intelligence platform</p>
          </div>

          <form className="login-form" onSubmit={handleSubmit}>
            {/* Name */}
            <div className="login-input-group">
              <label className="input-label">Full Name</label>
              <div className="login-input-wrapper">
                <HiOutlineUser className="login-input-icon" />
                <input className="input login-input" placeholder="Fahad Hassan" value={form.name} onChange={set('name')} required />
              </div>
            </div>

            {/* Contact */}
            <div className="login-input-group" style={{ position: 'relative' }}>
              <label className="input-label">Contact Number</label>
              <div className="phone-input-wrapper">
                {/* Custom country code button */}
                <div className="phone-code-btn" onClick={() => setCodeOpen((o) => !o)}>
                  <span>{COUNTRY_CODES.find((c) => c.code === countryCode)?.flag}</span>
                  <span className="phone-code-text">{countryCode}</span>
                  <span className="phone-code-chevron">{codeOpen ? '▲' : '▼'}</span>
                </div>

                {/* Dropdown list */}
                {codeOpen && (
                  <div className="phone-code-dropdown">
                    {COUNTRY_CODES.map((c) => (
                      <div
                        key={c.code}
                        className={`phone-code-option${countryCode === c.code ? ' active' : ''}`}
                        onClick={() => { setCountryCode(c.code); setCodeOpen(false); }}
                      >
                        <span>{c.flag}</span>
                        <span className="option-name">{c.name}</span>
                        <span className="option-code">{c.code}</span>
                      </div>
                    ))}
                  </div>
                )}

                <input
                  className="input phone-number-input"
                  placeholder="300 1234567"
                  value={form.contact_number}
                  onChange={set('contact_number')}
                  onFocus={() => setCodeOpen(false)}
                />
              </div>
            </div>

            {/* Email */}
            <div className="login-input-group">
              <label className="input-label">Email Address</label>
              <div className="login-input-wrapper">
                <HiOutlineEnvelope className="login-input-icon" />
                <input className="input login-input" type="email" placeholder="you@company.com" value={form.email} onChange={set('email')} required />
              </div>
            </div>

            {/* Department */}
            <div className="login-input-group">
              <label className="input-label">Department</label>
              <select className="input login-select" value={form.department} onChange={set('department')} required>
                <option value="" disabled>Select department...</option>
                {DEPARTMENTS.map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </div>

            {/* Role */}
            <div className="login-input-group">
              <label className="input-label">I am a...</label>
              <select className="input login-select" value={form.role} onChange={set('role')} required>
                {ROLES.map((r) => (
                  <option key={r.value} value={r.value}>{r.label}</option>
                ))}
              </select>
            </div>

            {/* Password */}
            <div className="login-input-group">
              <label className="input-label">Password</label>
              <div className="login-input-wrapper">
                <HiOutlineLockClosed className="login-input-icon" />
                <input className="input login-input" type={showPw ? 'text' : 'password'} placeholder="Create a strong password" value={form.password} onChange={set('password')} required />
                <button type="button" className="login-eye-btn" onClick={() => setShowPw(!showPw)}>
                  {showPw ? <HiOutlineEyeSlash /> : <HiOutlineEye />}
                </button>
              </div>

              {/* Password Criteria Checklist */}
              {form.password.length > 0 && (
                <ul className="pw-checklist">
                  {PASSWORD_RULES.map((rule, i) => {
                    const pass = rule.test(form.password);
                    return (
                      <li key={i} className={pass ? 'pw-rule-pass' : 'pw-rule-fail'}>
                        {pass ? <HiOutlineCheckCircle /> : <HiOutlineXCircle />}
                        <span>{rule.label}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Confirm Password */}
            <div className="login-input-group">
              <label className="input-label">Confirm Password</label>
              <div className="login-input-wrapper">
                <HiOutlineLockClosed className="login-input-icon" />
                <input className="input login-input" type={showCpw ? 'text' : 'password'} placeholder="Re-enter password" value={form.confirmPassword} onChange={set('confirmPassword')} required />
                <button type="button" className="login-eye-btn" onClick={() => setShowCpw(!showCpw)}>
                  {showCpw ? <HiOutlineEyeSlash /> : <HiOutlineEye />}
                </button>
              </div>
              {form.confirmPassword.length > 0 && !passwordsMatch && (
                <p className="pw-mismatch">Passwords do not match</p>
              )}
            </div>

            <Button type="submit" variant="primary" size="lg" fullWidth loading={loading} disabled={!canSubmit || loading}>
              Create Account
            </Button>

            <p className="login-hint">
              Already have an account?{' '}
              <Link to="/login" className="signup-link">Sign In</Link>
            </p>
          </form>
        </div>
      </div>
    </div>
  );
}
