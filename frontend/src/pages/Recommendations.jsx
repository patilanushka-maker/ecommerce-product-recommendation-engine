import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import EmptyState from '../components/EmptyState';
import ErrorMessage from '../components/ErrorMessage';
import LoadingSpinner from '../components/LoadingSpinner';
import RecommendationCard from '../components/RecommendationCard';
import { fetchRecommendations } from '../services/recommendationService';
import { fetchUsers } from '../services/userService';

export default function Recommendations() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialUser = searchParams.get('user') || 'U0001';

  const [userId, setUserId] = useState(initialUser);
  const [topN, setTopN] = useState(10);
  const [maxPerCategory, setMaxPerCategory] = useState(3);

  const [sampleUsers, setSampleUsers] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchUsers({ skip: 0, limit: 50 })
      .then((data) => setSampleUsers(data.users || []))
      .catch(() => {
        // Users dropdown is optional; manual entry still works
      });
  }, []);

  async function runRecommendations(targetUser, targetTopN, targetMaxCat) {
    const cleaned = String(targetUser || '').trim();
    if (!cleaned) {
      setError('Please enter or select a valid user ID.');
      setResult(null);
      return;
    }

    setLoading(true);
    setError('');
    try {
      const data = await fetchRecommendations({
        userId: cleaned,
        topN: Number(targetTopN),
        maxPerCategory: Number(targetMaxCat),
      });
      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to fetch recommendations.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const paramUser = searchParams.get('user');
    if (paramUser && paramUser !== userId) {
      setUserId(paramUser);
      runRecommendations(paramUser, topN, maxPerCategory);
    } else if (!result && !loading) {
      runRecommendations(initialUser, topN, maxPerCategory);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  function handleSubmit(event) {
    event.preventDefault();
    const cleaned = userId.trim();
    if (cleaned) {
      setSearchParams({ user: cleaned });
    }
    runRecommendations(cleaned, topN, maxPerCategory);
  }

  return (
    <div className="page section">
      <div className="container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Personalized Recommendations</h1>
            <p className="page-subtitle">
              Query the live FastAPI recommendation engine for warm, cold-start (e.g. U0081), or
              unknown (e.g. U9999) users.
            </p>
          </div>
        </div>

        <form className="control-panel" onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="user-id-input">Synthetic User ID</label>
            <input
              id="user-id-input"
              type="text"
              list="synthetic-user-options"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="e.g. U0001, U0081, U9999"
              required
            />
            <datalist id="synthetic-user-options">
              {sampleUsers.map((u) => (
                <option key={u.user_id} value={u.user_id} />
              ))}
              <option value="U0081" />
              <option value="U9999" />
            </datalist>
          </div>

          <div className="form-group">
            <label htmlFor="top-n-input">Recommendations (top_n)</label>
            <input
              id="top-n-input"
              type="number"
              min={1}
              max={50}
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
            />
          </div>

          <div className="form-group">
            <label htmlFor="max-cat-input">Max Per Category</label>
            <input
              id="max-cat-input"
              type="number"
              min={1}
              max={20}
              value={maxPerCategory}
              onChange={(e) => setMaxPerCategory(Number(e.target.value))}
            />
          </div>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Loading...' : 'Get Recommendations'}
            </button>
          </div>
        </form>

        <div className="quick-presets">
          <span className="presets-label">Quick presets:</span>
          {[
            { id: 'U0001', label: 'Warm User (U0001)' },
            { id: 'U0081', label: 'Cold-Start User (U0081)' },
            { id: 'U9999', label: 'Unknown User (U9999)' },
          ].map((preset) => {
            const isActive = userId.trim().toUpperCase() === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                className={`btn btn-chip ${isActive ? 'btn-chip-active' : ''}`}
                aria-pressed={isActive}
                onClick={() => {
                  setUserId(preset.id);
                  setSearchParams({ user: preset.id });
                  runRecommendations(preset.id, topN, maxPerCategory);
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        {loading && (
          <LoadingSpinner
            variant="cards"
            count={Math.min(Math.max(Number(topN) || 6, 3), 6)}
            label="Generating hybrid recommendations..."
          />
        )}
        {!loading && error && (
          <ErrorMessage
            title="Recommendation request failed"
            message={error}
            onRetry={() => runRecommendations(userId, topN, maxPerCategory)}
          />
        )}

        {!loading && !error && result && (
          <>
            <section className="metrics-bar" aria-label="Recommendation metadata">
              <div className="metric-box">
                <span className="metric-label">User ID</span>
                <strong className="metric-value">{result.user_id}</strong>
              </div>
              <div className="metric-box">
                <span className="metric-label">User Type</span>
                <strong className="metric-value">
                  <span
                    className={`status-dot ${result.is_cold_start ? 'dot-warn' : 'dot-ok'}`}
                    aria-hidden="true"
                  />
                  <span>{result.is_cold_start ? 'Cold-Start / Unknown' : 'Warm (Has History)'}</span>
                </strong>
              </div>
              <div className="metric-box">
                <span className="metric-label">Candidates Evaluated</span>
                <strong className="metric-value">{result.candidate_count}</strong>
              </div>
              <div className="metric-box">
                <span className="metric-label">Returned</span>
                <strong className="metric-value">{result.recommendation_count}</strong>
              </div>
              <div className="metric-box">
                <span className="metric-label">API Latency</span>
                <strong className="metric-value">{Number(result.latency_ms).toFixed(1)} ms</strong>
              </div>
            </section>

            {result.is_cold_start && (
              <div className="cold-start-banner" role="note">
                <strong>Cold-Start Handling Active:</strong> User{' '}
                <strong>{result.user_id}</strong> has no historical training interactions.
                Candidates are generated via training-period popularity fallback before ranking and
                post-processing.
              </div>
            )}

            {result.recommendations.length === 0 ? (
              <EmptyState
                title="No recommendations returned"
                message="No eligible products matched the current user and filter constraints."
              />
            ) : (
              <div className="grid grid-3">
                {result.recommendations.map((item, idx) => (
                  <RecommendationCard key={item.item_id} item={item} rank={idx + 1} />
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
