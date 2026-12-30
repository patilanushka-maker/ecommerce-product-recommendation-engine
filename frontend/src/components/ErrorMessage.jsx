export default function ErrorMessage({ title = 'Something went wrong', message, onRetry }) {
  return (
    <div className="state-box state-error" role="alert">
      <h3 className="state-title">{title}</h3>
      <p className="state-text">{message}</p>
      {onRetry && (
        <button type="button" className="btn btn-secondary" onClick={onRetry}>
          Try Again
        </button>
      )}
    </div>
  );
}
