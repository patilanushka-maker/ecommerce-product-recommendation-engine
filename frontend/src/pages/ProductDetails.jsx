import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import ErrorMessage from '../components/ErrorMessage';
import LoadingSpinner from '../components/LoadingSpinner';
import ProductImage from '../components/ProductImage';
import { fetchProductById } from '../services/productService';

export default function ProductDetails() {
  const { itemId } = useParams();
  const [product, setProduct] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  async function loadProduct() {
    setLoading(true);
    setError('');
    try {
      const data = await fetchProductById(itemId);
      setProduct(data);
    } catch (err) {
      setError(err.message || 'Unable to load product details.');
      setProduct(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadProduct();
  }, [itemId]);

  return (
    <div className="page section">
      <div className="container">
        <div className="breadcrumb">
          <Link to="/products" className="btn btn-outline">
            &larr; Back to Products
          </Link>
        </div>

        {loading && <LoadingSpinner variant="detail" label={`Loading product ${itemId}...`} />}
        {!loading && error && (
          <ErrorMessage
            title="Product not available"
            message={error}
            onRetry={loadProduct}
          />
        )}

        {!loading && !error && product && (
          <article className="detail-card detail-layout">
            <div className="detail-media-col">
              <ProductImage product={product} variant="detail" eager />
            </div>

            <div className="detail-info-col">
              <div className="detail-header">
                <span className="badge badge-category">{product.category || 'Uncategorized'}</span>
                <span className="item-id">Product ID: {product.item_id}</span>
              </div>

              <h1 className="detail-title">{product.title}</h1>
              <p className="detail-price">${Number(product.price).toFixed(2)}</p>

              <dl className="detail-grid">
                <div>
                  <dt>Brand</dt>
                  <dd>{product.brand || 'Not specified'}</dd>
                </div>
                <div>
                  <dt>Category</dt>
                  <dd>{product.category || 'Uncategorized'}</dd>
                </div>
              </dl>

              <div className="detail-section">
                <h2>Description</h2>
                <p>{product.desc_text || 'No description provided in the catalogue.'}</p>
              </div>

              {product.tags && (
                <div className="detail-section">
                  <h2>Catalogue Tags</h2>
                  <div className="sources-list">
                    {product.tags
                      .split(/\s+/)
                      .filter(Boolean)
                      .map((tag) => (
                        <span key={tag} className="source-chip">
                          {tag}
                        </span>
                      ))}
                  </div>
                </div>
              )}
            </div>
          </article>
        )}
      </div>
    </div>
  );
}
