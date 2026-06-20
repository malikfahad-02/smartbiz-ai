import { useState, useEffect } from 'react';
import { authHeaders } from '@/services/api';

// ── Bar gradients — unique per product, cycles if > 8 ────────────────────────
const BAR_GRADIENTS = [
  ['#3b82f6', '#6366f1'],  // blue → indigo
  ['#8b5cf6', '#a78bfa'],  // violet
  ['#10b981', '#34d399'],  // emerald
  ['#f59e0b', '#fbbf24'],  // amber
  ['#ef4444', '#f87171'],  // rose
  ['#06b6d4', '#22d3ee'],  // cyan
  ['#f97316', '#fb923c'],  // orange
  ['#ec4899', '#f472b6'],  // pink
];

// ── Currency formatter ────────────────────────────────────────────────────────
const formatCurrency = (value) =>
  new Intl.NumberFormat('en-US', {
    style:                'currency',
    currency:             'USD',
    maximumFractionDigits: 0,
  }).format(value);


export default function TopProductsChart({ limit = 10 }) {
  const [products, setProducts] = useState([]);
  const [loading,  setLoading]  = useState(true);
  const [error,    setError]    = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`/api/reports/top-products?limit=${limit}`, { headers: authHeaders() });
        console.log('[TopProductsChart] HTTP status:', res.status);
        if (!res.ok) {
          const errText = await res.text();
          console.error('[TopProductsChart] Non-200 response:', errText);
          throw new Error(`Server returned ${res.status}: ${errText.slice(0, 200)}`);
        }
        const data = await res.json();
        console.log('[TopProductsChart] API response:', data);
        if (data.debug_error) {
          console.error('[TopProductsChart] Backend error:', data.debug_error);
          setError(`Backend error: ${data.debug_error}`);
          return;
        }
        setProducts(Array.isArray(data.products) ? data.products : []);
      } catch (err) {
        console.error('[TopProductsChart] Fetch failed:', err);
        setError(err.message || 'Failed to load product data. Please try again.');
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, [limit]);

  return (
    <div className="dashboard-chart-card card-static">

      {/* ── Header ── */}
      <div className="flex items-center justify-between mb-6">
        <div>
          <h3 className="chart-title" style={{ marginBottom: 2 }}>
            Top Selling Products
          </h3>
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Ranked by all-time revenue
          </p>
        </div>
        {!loading && !error && products.length > 0 && (
          <span style={{
            fontSize: '0.7rem',
            fontWeight: 700,
            letterSpacing: '0.06em',
            textTransform: 'uppercase',
            color: '#3b82f6',
            background: 'rgba(59,130,246,0.1)',
            border: '1px solid rgba(59,130,246,0.25)',
            padding: '4px 10px',
            borderRadius: 99,
          }}>
            Top {products.length}
          </span>
        )}
      </div>

      {/* ── Loading State ── */}
      {loading && (
        <div className="space-y-5 animate-pulse">
          {[...Array(4)].map((_, i) => (
            <div key={i}>
              <div className="flex justify-between mb-2">
                <div className="h-3 rounded-md w-2/5" style={{ background: 'rgba(255,255,255,0.07)' }} />
                <div className="h-3 rounded-md w-1/6" style={{ background: 'rgba(255,255,255,0.07)' }} />
              </div>
              <div className="w-full rounded-full" style={{ height: 6, background: 'rgba(255,255,255,0.06)' }}>
                <div
                  className="h-full rounded-full"
                  style={{ width: `${70 - i * 15}%`, background: 'rgba(255,255,255,0.1)' }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* ── Error State ── */}
      {!loading && error && (
        <div className="flex flex-col items-center justify-center py-10 text-center">
          <div className="text-3xl mb-2">⚠️</div>
          <p className="text-sm font-medium" style={{ color: '#f87171' }}>{error}</p>
          <button
            onClick={() => window.location.reload()}
            className="mt-3 text-xs font-semibold hover:underline"
            style={{ color: '#60a5fa' }}
          >
            Retry
          </button>
        </div>
      )}

      {/* ── Empty State ── */}
      {!loading && !error && products.length === 0 && (
        <div className="flex flex-col items-center justify-center py-12 text-center">
          <div className="text-4xl mb-3">📦</div>
          <p className="text-sm font-semibold" style={{ color: 'var(--text-secondary)' }}>
            No sales data yet
          </p>
          <p className="text-xs mt-1" style={{ color: 'var(--text-muted)' }}>
            Sales will appear here once transactions are recorded.
          </p>
        </div>
      )}

      {/* ── Chart Rows ── */}
      {!loading && !error && products.length > 0 && (
        <div className="space-y-5">
          {products.map((product, index) => {
            const [gradFrom, gradTo] = BAR_GRADIENTS[index % BAR_GRADIENTS.length];

            return (
              <div key={product.item_name} className="group">

                {/* ── Row Header ── */}
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    {/* Rank badge — gold gradient for #1, subtle for rest */}
                    <span style={{
                      flexShrink: 0,
                      width: 22,
                      height: 22,
                      borderRadius: '50%',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      fontSize: '0.65rem',
                      fontWeight: 700,
                      background: index === 0
                        ? 'linear-gradient(135deg, #f59e0b, #fbbf24)'
                        : 'rgba(255,255,255,0.08)',
                      color: index === 0 ? '#1c1917' : 'rgba(255,255,255,0.45)',
                    }}>
                      {index + 1}
                    </span>
                    {/* Product name — always white */}
                    <span style={{
                      fontSize: '0.875rem',
                      fontWeight: 600,
                      color: '#ffffff',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}>
                      {product.item_name}
                    </span>
                  </div>

                  {/* Revenue + percentage */}
                  <div className="flex items-center gap-3 shrink-0 ml-3">
                    <span style={{ fontSize: '0.78rem', color: 'rgba(255,255,255,0.4)', fontWeight: 500 }}>
                      {formatCurrency(product.total_revenue)}
                    </span>
                    <span style={{
                      fontSize: '0.78rem',
                      fontWeight: 700,
                      minWidth: 42,
                      textAlign: 'right',
                      color: gradFrom,
                    }}>
                      {product.percentage}%
                    </span>
                  </div>
                </div>

                {/* ── Gradient bar (pure CSS — no charting library) ── */}
                <div
                  className="w-full rounded-full overflow-hidden"
                  style={{ height: 6, background: 'rgba(255,255,255,0.07)' }}
                >
                  <div
                    className="h-full rounded-full transition-all duration-700 ease-out"
                    style={{
                      width: `${Math.max(product.percentage, 1)}%`,
                      background: `linear-gradient(90deg, ${gradFrom}, ${gradTo})`,
                    }}
                    role="progressbar"
                    aria-valuenow={product.percentage}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`${product.item_name}: ${product.percentage}%`}
                  />
                </div>

                {/* ── Hover detail: quantity sold ── */}
                <p
                  className="mt-1.5 opacity-0 group-hover:opacity-100 transition-opacity duration-150"
                  style={{ fontSize: '0.72rem', color: 'rgba(255,255,255,0.3)' }}
                >
                  {product.total_qty.toLocaleString()} units sold
                </p>

              </div>
            );
          })}
        </div>
      )}

      {/* ── Footer ── */}
      {!loading && !error && products.length > 0 && (
        <div
          className="mt-6 pt-4 flex items-center justify-between"
          style={{
            borderTop: '1px solid rgba(255,255,255,0.07)',
            fontSize: '0.72rem',
            color: 'rgba(255,255,255,0.3)',
          }}
        >
          <span>Based on all-time revenue</span>
          <span>
            {products.reduce((sum, p) => sum + p.percentage, 0).toFixed(1)}% of total captured
          </span>
        </div>
      )}

    </div>
  );
}
