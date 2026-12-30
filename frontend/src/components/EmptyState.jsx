export default function EmptyState({ title = 'No results found', message, action }) {
  return (
    <div className="state-box">
      <h3 className="state-title">{title}</h3>
      <p className="state-text">{message}</p>
      {action && <div className="state-action">{action}</div>}
    </div>
  );
}
