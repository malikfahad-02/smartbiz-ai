/**
 * AttendancePage.jsx
 * Admin attendance management page — mark employees as Present / Absent / Leave
 * for any given date, with bulk actions and save functionality.
 */

import { useState, useEffect, useCallback } from 'react';
import { getAttendance, markAttendance } from '@/services/api';
import toast from 'react-hot-toast';
import {
  HiOutlineCalendarDays,
  HiOutlineCheckCircle,
  HiOutlineXCircle,
  HiOutlineClock,
  HiOutlineArrowPath,
  HiOutlineChevronLeft,
  HiOutlineChevronRight,
} from 'react-icons/hi2';
import './AttendancePage.css';

const STATUS_OPTIONS = ['Present', 'Absent', 'Leave'];

const STATUS_STYLES = {
  Present: {
    bg: 'rgba(16, 185, 129, 0.12)',
    border: 'rgba(16, 185, 129, 0.35)',
    color: '#34d399',
    icon: HiOutlineCheckCircle,
    dotColor: '#22c55e',
  },
  Absent: {
    bg: 'rgba(239, 68, 68, 0.12)',
    border: 'rgba(239, 68, 68, 0.35)',
    color: '#f87171',
    icon: HiOutlineXCircle,
    dotColor: '#ef4444',
  },
  Leave: {
    bg: 'rgba(245, 158, 11, 0.12)',
    border: 'rgba(245, 158, 11, 0.35)',
    color: '#fbbf24',
    icon: HiOutlineClock,
    dotColor: '#f59e0b',
  },
};

function formatDate(dateStr) {
  const d = new Date(dateStr + 'T00:00:00');
  return d.toLocaleDateString('en-US', {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });
}

function getTodayStr() {
  const d = new Date();
  return d.getFullYear() + '-' +
    String(d.getMonth() + 1).padStart(2, '0') + '-' +
    String(d.getDate()).padStart(2, '0');
}

export default function AttendancePage() {
  const [selectedDate, setSelectedDate] = useState(getTodayStr());
  const [employees, setEmployees] = useState([]);
  const [attendance, setAttendance] = useState({});  // { employee_id: status }
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [stats, setStats] = useState({ total: 0, marked: 0 });
  const [hasChanges, setHasChanges] = useState(false);

  const fetchAttendance = useCallback(async (dateStr) => {
    setLoading(true);
    try {
      const result = await getAttendance(dateStr);
      if (result.success && result.data) {
        const data = result.data;
        setEmployees(data.employees || []);
        setStats({ total: data.total || 0, marked: data.marked || 0 });

        // Build attendance map from fetched data
        const map = {};
        for (const emp of (data.employees || [])) {
          if (emp.status) {
            map[emp.employee_id] = emp.status;
          }
        }
        setAttendance(map);
        setHasChanges(false);
      }
    } catch (err) {
      console.error('Failed to fetch attendance:', err);
      toast.error('Failed to load attendance data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAttendance(selectedDate);
  }, [selectedDate, fetchAttendance]);

  // Listen for database updates (from chat or other pages)
  useEffect(() => {
    const handler = () => fetchAttendance(selectedDate);
    window.addEventListener('databaseUpdated', handler);
    return () => window.removeEventListener('databaseUpdated', handler);
  }, [selectedDate, fetchAttendance]);

  const handleStatusChange = (employeeId, status) => {
    setAttendance((prev) => ({ ...prev, [employeeId]: status }));
    setHasChanges(true);
  };

  const markAllAs = (status) => {
    const map = {};
    for (const emp of employees) {
      map[emp.employee_id] = status;
    }
    setAttendance(map);
    setHasChanges(true);
  };

  const handleSave = async () => {
    if (Object.keys(attendance).length === 0) {
      toast.error('No attendance records to save.');
      return;
    }

    setSaving(true);
    try {
      const records = Object.entries(attendance).map(([empId, status]) => ({
        employee_id: parseInt(empId, 10),
        status,
      }));

      const result = await markAttendance(selectedDate, records);
      if (result.success) {
        const data = result.data || {};
        toast.success(data.message || 'Attendance saved successfully!');
        setHasChanges(false);
        // Refresh to get updated stats
        fetchAttendance(selectedDate);
        window.dispatchEvent(new CustomEvent('databaseUpdated'));
      } else {
        toast.error(result.error || 'Failed to save attendance.');
      }
    } catch (err) {
      console.error('Save attendance failed:', err);
      toast.error('Network error while saving attendance.');
    } finally {
      setSaving(false);
    }
  };

  const navigateDay = (delta) => {
    const d = new Date(selectedDate + 'T00:00:00');
    d.setDate(d.getDate() + delta);
    const newDate = d.getFullYear() + '-' +
      String(d.getMonth() + 1).padStart(2, '0') + '-' +
      String(d.getDate()).padStart(2, '0');
    setSelectedDate(newDate);
  };

  const markedCount = Object.keys(attendance).length;
  const presentCount = Object.values(attendance).filter(s => s === 'Present').length;
  const absentCount = Object.values(attendance).filter(s => s === 'Absent').length;
  const leaveCount = Object.values(attendance).filter(s => s === 'Leave').length;

  return (
    <div className="attendance-page fade-in">
      {/* Header */}
      <div className="attendance-header">
        <div className="attendance-header-left">
          <h1 className="attendance-title">
            <HiOutlineCalendarDays className="attendance-title-icon" />
            Attendance Management
          </h1>
          <p className="attendance-subtitle">
            Mark and manage daily employee attendance
          </p>
        </div>

        <div className="attendance-header-right">
          {hasChanges && (
            <button
              className="attendance-save-btn"
              onClick={handleSave}
              disabled={saving}
            >
              {saving ? (
                <>
                  <HiOutlineArrowPath className="spin" style={{ width: 16, height: 16 }} />
                  Saving...
                </>
              ) : (
                <>
                  <HiOutlineCheckCircle style={{ width: 16, height: 16 }} />
                  Save Attendance
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Date Picker & Stats Bar */}
      <div className="attendance-controls">
        <div className="attendance-date-nav">
          <button className="date-nav-btn" onClick={() => navigateDay(-1)} title="Previous Day">
            <HiOutlineChevronLeft />
          </button>
          <div className="date-picker-wrap">
            <input
              type="date"
              className="attendance-date-input"
              value={selectedDate}
              onChange={(e) => setSelectedDate(e.target.value)}
            />
            <span className="date-display">{formatDate(selectedDate)}</span>
          </div>
          <button className="date-nav-btn" onClick={() => navigateDay(1)} title="Next Day">
            <HiOutlineChevronRight />
          </button>
          <button
            className="date-today-btn"
            onClick={() => setSelectedDate(getTodayStr())}
            title="Go to Today"
          >
            Today
          </button>
        </div>

        <div className="attendance-stats">
          <div className="stat-chip stat-total">
            <span className="stat-label">Total</span>
            <span className="stat-value">{employees.length}</span>
          </div>
          <div className="stat-chip stat-present">
            <span className="stat-dot" style={{ background: '#22c55e' }} />
            <span className="stat-label">Present</span>
            <span className="stat-value">{presentCount}</span>
          </div>
          <div className="stat-chip stat-absent">
            <span className="stat-dot" style={{ background: '#ef4444' }} />
            <span className="stat-label">Absent</span>
            <span className="stat-value">{absentCount}</span>
          </div>
          <div className="stat-chip stat-leave">
            <span className="stat-dot" style={{ background: '#f59e0b' }} />
            <span className="stat-label">Leave</span>
            <span className="stat-value">{leaveCount}</span>
          </div>
        </div>
      </div>

      {/* Quick Actions */}
      <div className="attendance-actions">
        <span className="actions-label">Quick Actions:</span>
        <button className="action-btn action-present" onClick={() => markAllAs('Present')}>
          <HiOutlineCheckCircle /> Mark All Present
        </button>
        <button className="action-btn action-absent" onClick={() => markAllAs('Absent')}>
          <HiOutlineXCircle /> Mark All Absent
        </button>
        <button className="action-btn action-refresh" onClick={() => fetchAttendance(selectedDate)}>
          <HiOutlineArrowPath /> Refresh
        </button>
      </div>

      {/* Employee Attendance Grid */}
      <div className="attendance-grid-card card-static">
        {loading ? (
          <div className="attendance-loading">
            <HiOutlineArrowPath className="spin" style={{ width: 24, height: 24 }} />
            <span>Loading attendance data...</span>
          </div>
        ) : employees.length === 0 ? (
          <div className="attendance-empty">
            <span className="empty-icon">👥</span>
            <p>No active employees found.</p>
            <p className="empty-sub">Add employees via the HR module or Chat Assistant.</p>
          </div>
        ) : (
          <div className="attendance-table-wrap">
            <table className="attendance-table">
              <thead>
                <tr>
                  <th style={{ width: '50px' }}>#</th>
                  <th>Employee</th>
                  <th>Department</th>
                  <th style={{ width: '140px', textAlign: 'center' }}>Status</th>
                  <th style={{ textAlign: 'center' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {employees.map((emp, idx) => {
                  const currentStatus = attendance[emp.employee_id] || null;
                  const style = currentStatus ? STATUS_STYLES[currentStatus] : null;

                  return (
                    <tr key={emp.employee_id} className={currentStatus ? 'row-marked' : ''}>
                      <td className="cell-index">{idx + 1}</td>
                      <td className="cell-name">
                        <div className="emp-avatar">
                          {emp.full_name.charAt(0).toUpperCase()}
                        </div>
                        <div className="emp-info">
                          <span className="emp-name">{emp.full_name}</span>
                          <span className="emp-id">ID: {emp.employee_id}</span>
                        </div>
                      </td>
                      <td className="cell-dept">
                        {emp.department || <span className="text-muted">—</span>}
                      </td>
                      <td className="cell-status" style={{ textAlign: 'center' }}>
                        {currentStatus ? (
                          <span
                            className="status-badge"
                            style={{
                              background: style.bg,
                              border: `1px solid ${style.border}`,
                              color: style.color,
                            }}
                          >
                            <span className="status-dot" style={{ background: style.dotColor }} />
                            {currentStatus}
                          </span>
                        ) : (
                          <span className="status-unmarked">Not marked</span>
                        )}
                      </td>
                      <td className="cell-actions">
                        <div className="action-btns">
                          {STATUS_OPTIONS.map((status) => {
                            const sStyle = STATUS_STYLES[status];
                            const isActive = currentStatus === status;
                            return (
                              <button
                                key={status}
                                className={`mark-btn ${isActive ? 'mark-btn-active' : ''}`}
                                onClick={() => handleStatusChange(emp.employee_id, status)}
                                style={isActive ? {
                                  background: sStyle.bg,
                                  borderColor: sStyle.border,
                                  color: sStyle.color,
                                } : {}}
                                title={`Mark as ${status}`}
                              >
                                {status === 'Present' && <HiOutlineCheckCircle />}
                                {status === 'Absent' && <HiOutlineXCircle />}
                                {status === 'Leave' && <HiOutlineClock />}
                                <span className="mark-btn-label">{status}</span>
                              </button>
                            );
                          })}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Footer Save Bar (sticky when there are changes) */}
      {hasChanges && (
        <div className="attendance-footer-bar">
          <div className="footer-bar-info">
            <span className="footer-bar-count">{markedCount} of {employees.length}</span>
            <span className="footer-bar-label">employees marked</span>
          </div>
          <button
            className="attendance-save-btn footer-save-btn"
            onClick={handleSave}
            disabled={saving}
          >
            {saving ? 'Saving...' : 'Save Attendance'}
          </button>
        </div>
      )}
    </div>
  );
}
