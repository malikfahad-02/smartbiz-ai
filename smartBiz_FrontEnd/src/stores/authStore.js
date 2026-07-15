import { create } from 'zustand';
import { loginUser } from '@/services/api';

const useAuthStore = create((set) => ({
  user: JSON.parse(localStorage.getItem('smartbiz_user') || 'null'),
  token: localStorage.getItem('smartbiz_token') || null,
  // A session is only valid if we hold a JWT — the backend now requires it.
  isAuthenticated: !!localStorage.getItem('smartbiz_token'),
  isLoading: false,
  error: null,

  setToken: (token) => {
    if (token) localStorage.setItem('smartbiz_token', token);
    else localStorage.removeItem('smartbiz_token');
    set({ token, isAuthenticated: !!token });
  },

  login: async (email, password) => {
    set({ isLoading: true, error: null });
    try {
      const result = await loginUser(email, password);
      if (result.success) {
        const data = result.data;
        localStorage.setItem('smartbiz_user', JSON.stringify(data));
        if (data.access_token) {
          localStorage.setItem('smartbiz_token', data.access_token);
        }
        set({
          user: data,
          token: data.access_token || null,
          isAuthenticated: !!data.access_token,
          isLoading: false,
        });
        return true;
      }
      set({ error: result.error || 'Invalid credentials', isLoading: false });
      return false;
    } catch (err) {
      set({ error: 'Login failed. Please try again.', isLoading: false });
      return false;
    }
  },

  clearAuth: () => {
    localStorage.removeItem('smartbiz_user');
    localStorage.removeItem('smartbiz_token');
    set({ user: null, token: null, isAuthenticated: false, error: null });
  },

  logout: () => {
    localStorage.removeItem('smartbiz_user');
    localStorage.removeItem('smartbiz_token');
    set({ user: null, token: null, isAuthenticated: false, error: null });
  },
}));

// ── Role selectors ───────────────────────────────────────────────────────────
// The 4-value role ("Admin" | "Manager" | "Cashier" | "Accountant") lives on the
// stored `user` object (from the login response) and survives refresh because
// `user` is hydrated from localStorage on init.
export const useRole = () => useAuthStore((s) => s.user?.role || null);
export const useIsAdmin = () => useAuthStore((s) => s.user?.role === 'Admin');
export const useIsManager = () => useAuthStore((s) => ['Admin', 'Manager'].includes(s.user?.role));
export const useCanAccessFinance = () =>
  useAuthStore((s) => ['Admin', 'Manager', 'Accountant'].includes(s.user?.role));

export default useAuthStore;
