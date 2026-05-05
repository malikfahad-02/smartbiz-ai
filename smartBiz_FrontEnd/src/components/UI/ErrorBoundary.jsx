import { Component } from 'react';

/**
 * Global React Error Boundary
 *
 * Catches synchronous render-cycle errors in the wrapped subtree and
 * renders a styled fallback instead of crashing the whole app.
 *
 * Usage (see App.jsx):
 *   <ErrorBoundary>
 *     <SomePage />
 *   </ErrorBoundary>
 *
 * The boundary resets itself when the key prop changes, so you can
 * use <ErrorBoundary key={location.pathname}> inside a router to
 * auto-reset on navigation.
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, info: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, info) {
    // Surface to console so DevTools / Sentry can still capture it.
    console.error('[ErrorBoundary] Caught render error:', error, info?.componentStack);
    this.setState({ info });
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null, info: null });
  };

  render() {
    if (!this.state.hasError) return this.props.children;

    const isDev = import.meta.env.DEV;

    return (
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: '60vh',
          padding: '32px',
        }}
      >
        <div
          style={{
            background: '#fff1f2',
            border: '1px solid #fecdd3',
            borderRadius: '12px',
            padding: '32px 40px',
            maxWidth: '640px',
            width: '100%',
            boxShadow: '0 4px 24px rgba(220,38,38,0.08)',
          }}
        >
          <h2
            style={{
              margin: '0 0 8px',
              fontSize: '1.25rem',
              fontWeight: 700,
              color: '#dc2626',
            }}
          >
            🔴 Component Crashed
          </h2>
          <p
            style={{
              margin: '0 0 20px',
              fontSize: '0.9rem',
              color: '#7f1d1d',
            }}
          >
            Something went wrong while rendering this section.
            Check the browser console for details.
          </p>

          {/* Show stack trace in development only */}
          {isDev && this.state.error && (
            <pre
              style={{
                background: '#fee2e2',
                border: '1px solid #fca5a5',
                borderRadius: '8px',
                padding: '12px 16px',
                fontSize: '0.78rem',
                color: '#991b1b',
                overflowX: 'auto',
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
                marginBottom: '20px',
              }}
            >
              {String(this.state.error)}
              {this.state.info?.componentStack || ''}
            </pre>
          )}

          <button
            onClick={this.handleReset}
            style={{
              padding: '8px 20px',
              background: '#dc2626',
              color: '#fff',
              border: 'none',
              borderRadius: '6px',
              fontWeight: 600,
              fontSize: '0.9rem',
              cursor: 'pointer',
            }}
          >
            Try Again
          </button>
        </div>
      </div>
    );
  }
}
