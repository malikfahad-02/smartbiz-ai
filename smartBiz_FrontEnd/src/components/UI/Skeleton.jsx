import './Skeleton.css';

export default function Skeleton({ variant = 'text', width, height, count = 1, className = '' }) {
  const items = Array.from({ length: count }, (_, i) => i);

  if (variant === 'card') {
    return (
      <div className={`skeleton-card ${className}`}>
        <div className="skeleton skeleton-card-header" />
        <div className="skeleton skeleton-card-line" />
        <div className="skeleton skeleton-card-line short" />
      </div>
    );
  }

  if (variant === 'table-row') {
    return (
      <>
        {items.map((i) => (
          <tr key={i} className="skeleton-tr">
            <td colSpan="100%">
              <div className="skeleton skeleton-table-cell" />
            </td>
          </tr>
        ))}
      </>
    );
  }

  if (variant === 'avatar') {
    return <div className={`skeleton skeleton-avatar ${className}`} style={{ width: width || 40, height: height || 40 }} />;
  }

  return (
    <>
      {items.map((i) => (
        <div
          key={i}
          className={`skeleton skeleton-text ${className}`}
          style={{
            width: i === count - 1 && count > 1 ? '60%' : (width || '100%'),
            height: height || 16,
          }}
        />
      ))}
    </>
  );
}
