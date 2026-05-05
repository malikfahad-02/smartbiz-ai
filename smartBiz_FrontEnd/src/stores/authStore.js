import { create } from 'zustand';
import { loginUser } from '@/services/api';

const useAuthStore = create((set) => ({
  user: JSON.parse(localStorage.getItem('smartbiz_user') || 'null'),
  isAuthenticated: !!localStorage.getItem('smartbiz_user'),
  isLoading: false,
  error: null,

  login: async (email, password) => {
    set({ isLoading: true, error: null });
    try {
      const result = await loginUser(email, password);
      if (result.success) {
        localStorage.setItem('smartbiz_user', JSON.stringify(result.data));
        set({ user: result.data, isAuthenticated: true, isLoading: false });
        return true;
      }
      set({ error: 'Invalid credentials', isLoading: false });
      return false;
    } catch (err) {
      set({ error: 'Login failed. Please try again.', isLoading: false });
      return false;
    }
  },

  logout: () => {
    localStorage.removeItem('smartbiz_user');
    set({ user: null, isAuthenticated: false, error: null });
  },
}));

export default useAuthStore;
