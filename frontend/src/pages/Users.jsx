import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import EmptyState from '../components/EmptyState';
import ErrorMessage from '../components/ErrorMessage';
import LoadingSpinner from '../components/LoadingSpinner';
import { fetchUsers } from '../services/userService';

const PAGE_SIZE = 20;

export default function Users() {
  const navigate = useNavigate();
  const [users, setUsers] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  async function loadUsers(targetPage) {
    setLoading(true);
    setError('');
    try {
      const data = await fetchUsers({ skip: targetPage * PAGE_SIZE, limit: PAGE_SIZE });
      setUsers(data.users || []);
      setTotal(Number(data.total || 0));
    } catch (err) {
      setError(err.message || 'Failed to load synthetic users.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadUsers(page);
  }, [page]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="page section">
      <div className="container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Synthetic Users</h1>
            <p className="page-subtitle">
              Select any synthetic user ({total} total, zero real customer PII) to view their
              recommendations.
            </p>
          </div>
        </div>

        {loading && <LoadingSpinner variant="table" count={6} label="Loading synthetic users..." />}
        {!loading && error && (
          <ErrorMessage
            title="Could not load users"
            message={error}
            onRetry={() => loadUsers(page)}
          />
        )}
        {!loading && !error && users.length === 0 && (
          <EmptyState
            title="No users found"
            message="The backend user catalogue returned no records."
          />
        )}

        {!loading && !error && users.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>User ID</th>
                    <th>Age Group</th>
                    <th>Location</th>
                    <th>Registration Date</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {users.map((user) => (
                    <tr key={user.user_id}>
                      <td>
                        <strong>{user.user_id}</strong>
                      </td>
                      <td>{user.age_group || '—'}</td>
                      <td>{user.location || '—'}</td>
                      <td>{user.registration_date || '—'}</td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-outline"
                          onClick={() => navigate(`/recommendations?user=${user.user_id}`)}
                        >
                          View Recommendations
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination" aria-label="User pagination">
              <button
                type="button"
                className="btn btn-outline"
                disabled={page === 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
              >
                Previous
              </button>
              <span className="pagination-info">
                Page {page + 1} of {totalPages}
              </span>
              <button
                type="button"
                className="btn btn-outline"
                disabled={page + 1 >= totalPages}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
