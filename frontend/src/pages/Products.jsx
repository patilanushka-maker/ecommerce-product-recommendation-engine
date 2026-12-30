import { useEffect, useState } from 'react';
import EmptyState from '../components/EmptyState';
import ErrorMessage from '../components/ErrorMessage';
import LoadingSpinner from '../components/LoadingSpinner';
import ProductCard from '../components/ProductCard';
import { fetchProducts } from '../services/productService';

const PAGE_SIZE = 12;

export default function Products() {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  async function loadPage(targetPage) {
    setLoading(true);
    setError('');
    try {
      const data = await fetchProducts({ skip: targetPage * PAGE_SIZE, limit: PAGE_SIZE });
      setItems(data.items || []);
      setTotal(Number(data.total || 0));
    } catch (err) {
      setError(err.message || 'Failed to load products.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadPage(page);
  }, [page]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="page section">
      <div className="container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Product Catalogue</h1>
            <p className="page-subtitle">
              Browse all synthetic e-commerce products served by FastAPI ({total} total items).
            </p>
          </div>
        </div>

        {loading && <LoadingSpinner variant="cards" count={6} label="Loading product catalogue..." />}
        {!loading && error && (
          <ErrorMessage
            title="Failed to load products"
            message={error}
            onRetry={() => loadPage(page)}
          />
        )}
        {!loading && !error && items.length === 0 && (
          <EmptyState
            title="No products found"
            message="There are currently no products in the catalogue for this page."
          />
        )}

        {!loading && !error && items.length > 0 && (
          <>
            <div className="grid grid-3">
              {items.map((product) => (
                <ProductCard key={product.item_id} product={product} />
              ))}
            </div>

            <div className="pagination" aria-label="Product pagination">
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
