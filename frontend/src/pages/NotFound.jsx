import { Link } from 'react-router-dom';
import EmptyState from '../components/EmptyState';

export default function NotFound() {
  return (
    <div className="page section">
      <div className="container">
        <EmptyState
          title="404 — Page Not Found"
          message="The page you requested does not exist."
          action={
            <Link to="/" className="btn btn-primary">
              Return Home
            </Link>
          }
        />
      </div>
    </div>
  );
}
