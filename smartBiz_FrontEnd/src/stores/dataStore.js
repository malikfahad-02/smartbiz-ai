import { create } from 'zustand';
import { getData } from '@/services/api';

const useDataStore = create((set, get) => ({
  inventory: [],
  sales: [],
  finance: [],
  hr: [],
  customers: [],
  attendance: [],
  loading: {},
  error: {},

  fetchModule: async (moduleName) => {
    const tableMap = {
      inventory: 'inventory_items',
      sales: 'sale_records',
      finance: 'finance_entries',
      hr: 'hr_employees',
      customers: 'customers',
      attendance: 'attendance_logs',
    };

    set((state) => ({
      loading: { ...state.loading, [moduleName]: true },
      error: { ...state.error, [moduleName]: null },
    }));

    try {
      const result = await getData(tableMap[moduleName]);
      if (result.success) {
        set((state) => ({
          [moduleName]: result.data,
          loading: { ...state.loading, [moduleName]: false },
        }));
      }
    } catch (err) {
      set((state) => ({
        loading: { ...state.loading, [moduleName]: false },
        error: { ...state.error, [moduleName]: err.message },
      }));
    }
  },

  searchModule: async (moduleName, searchTerm) => {
    const tableMap = {
      inventory: 'inventory_items',
      sales: 'sale_records',
      finance: 'finance_entries',
      hr: 'hr_employees',
      customers: 'customers',
      attendance: 'attendance_logs',
    };

    set((state) => ({
      loading: { ...state.loading, [moduleName]: true },
    }));

    try {
      const result = await getData(tableMap[moduleName], { search: searchTerm });
      if (result.success) {
        set((state) => ({
          [moduleName]: result.data,
          loading: { ...state.loading, [moduleName]: false },
        }));
      }
    } catch (err) {
      set((state) => ({
        loading: { ...state.loading, [moduleName]: false },
        error: { ...state.error, [moduleName]: err.message },
      }));
    }
  },
}));

export default useDataStore;
