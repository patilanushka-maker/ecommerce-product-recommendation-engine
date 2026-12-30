export default function LoadingSpinner({ label = 'Loading...', variant = 'spinner', count = 6 }) {
  if (variant === 'cards') {
    return (
      <div role="status" aria-live="polite">
        <p className="loading-caption">
          <span className="spinner-inline" aria-hidden="true" />
          <span>{label}</span>
        </p>
        <div className="grid grid-3" aria-hidden="true">
          {Array.from({ length: count }).map((_, idx) => (
            <div key={idx} className="card skeleton-card">
              <div className="card-header">
                <div className="skeleton-block skeleton-line-sm" />
                <div className="skeleton-block skeleton-line-sm" />
              </div>
              <div className="skeleton-block skeleton-line-lg" />
              <div className="skeleton-block skeleton-line-md" />
              <div className="skeleton-block skeleton-panel" />
              <div className="skeleton-footer">
                <div className="skeleton-block skeleton-line-sm" />
                <div className="skeleton-block skeleton-btn" />
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (variant === 'detail') {
    return (
      <div role="status" aria-live="polite">
        <p className="loading-caption">
          <span className="spinner-inline" aria-hidden="true" />
          <span>{label}</span>
        </p>
        <div className="detail-card" aria-hidden="true">
          <div className="detail-header">
            <div className="skeleton-block skeleton-line-sm" />
            <div className="skeleton-block skeleton-line-sm" />
          </div>
          <div className="skeleton-block skeleton-line-lg" style={{ marginBottom: '0.8rem' }} />
          <div className="skeleton-block skeleton-line-sm" style={{ marginBottom: '1.25rem' }} />
          <div className="skeleton-block skeleton-panel" style={{ height: '76px', marginBottom: '1.25rem' }} />
          <div className="skeleton-block skeleton-line-md" />
        </div>
      </div>
    );
  }

  if (variant === 'table') {
    return (
      <div role="status" aria-live="polite">
        <p className="loading-caption">
          <span className="spinner-inline" aria-hidden="true" />
          <span>{label}</span>
        </p>
        <div className="table-wrap" aria-hidden="true">
          {Array.from({ length: count }).map((_, idx) => (
            <div key={idx} className="skeleton-table-row">
              <div className="skeleton-block skeleton-line-md" />
              <div className="skeleton-block skeleton-line-sm" />
              <div className="skeleton-block skeleton-line-md" />
              <div className="skeleton-block skeleton-line-md" />
              <div className="skeleton-block skeleton-btn" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="state-box" role="status" aria-live="polite">
      <div className="spinner" aria-hidden="true" />
      <p className="state-text">{label}</p>
    </div>
  );
}
