import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import EmptyState from '../components/EmptyState';
import ErrorMessage from '../components/ErrorMessage';
import LoadingSpinner from '../components/LoadingSpinner';
import ProductCard from '../components/ProductCard';
import { fetchHealth } from '../services/api';
import { fetchProducts } from '../services/productService';

const PIPELINE_STEPS = [
  {
    num: '01',
    title: 'Multi-Source Retrieval',
    detail: 'Co-occurrence, TF-IDF, FAISS & Popularity',
  },
  {
    num: '02',
    title: 'Hybrid Candidate Fusion',
    detail: 'Reciprocal-rank weighted merge & deduplication',
  },
  {
    num: '03',
    title: 'LightGBM LambdaMART',
    detail: '28 historical user, item & cross features',
  },
  {
    num: '04',
    title: 'Post-Processing',
    detail: 'Seen-item filter, category cap & fallback',
  },
];

export default function Home() {
  const [featured, setFeatured] = useState([]);
  const [catalogTotal, setCatalogTotal] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  async function loadHomeData() {
    setLoading(true);
    setError('');
    try {
      const [healthData, productsData] = await Promise.all([
        fetchHealth(),
        fetchProducts({ skip: 0, limit: 6 }),
      ]);
      setHealth(healthData);
      setFeatured(productsData.items || []);
      if (productsData.total !== undefined && productsData.total !== null) {
        setCatalogTotal(Number(productsData.total));
      }
    } catch (err) {
      setError(err.message || 'Failed to load featured products.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHomeData();
  }, []);

  const showcaseCategories = Array.from(
    new Set(featured.map((item) => item.category).filter(Boolean))
  );

  return (
    <div className="page">
      <section className="hero">
        <div className="container hero-inner">
          <div className="hero-content">
            <span className="hero-kicker">Hybrid ML &amp; DSA Portfolio</span>
            <h1 className="hero-title">E-Commerce Product Recommendation Engine</h1>
            <p className="hero-subtitle">
              A multi-stage recommendation platform combining collaborative co-occurrence, TF-IDF
              content similarity, FAISS vector search, and LightGBM LambdaMART ranking over a
              synthetic e-commerce catalogue.
            </p>
            <div className="hero-actions">
              <Link to="/recommendations" className="btn btn-primary">
                Try Recommendations
              </Link>
              <Link to="/products" className="btn btn-secondary">
                Browse Catalogue
              </Link>
              <Link to="/users" className="btn btn-outline">
                Explore Synthetic Users
              </Link>
            </div>

            {catalogTotal !== null && (
              <div className="hero-meta-strip" aria-label="Live catalogue summary">
                <span className="hero-meta-item">
                  <strong>{catalogTotal}</strong> catalogue products
                </span>
                <span className="hero-meta-divider" aria-hidden="true" />
                <span className="hero-meta-item">
                  <strong>4</strong> retrieval signals
                </span>
                <span className="hero-meta-divider" aria-hidden="true" />
                <span className="hero-meta-item">
                  <strong>28</strong> ranking features
                </span>
              </div>
            )}
          </div>

          <aside className="hero-card" aria-label="Recommendation pipeline overview">
            <div className="hero-card-header">
              <h2 className="hero-card-title">Pipeline Overview</h2>
              {health && (
                <div className="health-pill">
                  <span
                    className={`status-dot ${health.service_ready ? 'dot-ok' : 'dot-warn'}`}
                    aria-hidden="true"
                  />
                  <span>
                    API: <strong>{health.status}</strong>
                  </span>
                </div>
              )}
            </div>

            <ol className="pipeline-list">
              {PIPELINE_STEPS.map((step) => (
                <li key={step.num} className="pipeline-step-item">
                  <span className="pipeline-step-num" aria-hidden="true">
                    {step.num}
                  </span>
                  <div className="pipeline-step-body">
                    <span className="pipeline-step-title">{step.title}</span>
                    <span className="pipeline-step-detail">{step.detail}</span>
                  </div>
                </li>
              ))}
            </ol>
          </aside>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="section-header">
            <div>
              <h2 className="section-title">Featured Catalogue Products</h2>
              <p className="section-subtitle">
                Live sample from the FastAPI synthetic product catalogue.
              </p>
            </div>
            <div className="section-header-actions">
              {showcaseCategories.length > 0 && (
                <div className="showcase-cats" aria-label="Featured categories">
                  {showcaseCategories.map((cat) => (
                    <span key={cat} className="showcase-cat-pill">
                      {cat}
                    </span>
                  ))}
                </div>
              )}
              <Link to="/products" className="btn btn-outline">
                View All Products
              </Link>
            </div>
          </div>

          {loading && <LoadingSpinner variant="cards" count={6} label="Loading featured products..." />}
          {!loading && error && (
            <ErrorMessage
              title="Could not load featured products"
              message={error}
              onRetry={loadHomeData}
            />
          )}
          {!loading && !error && featured.length === 0 && (
            <EmptyState
              title="No featured products available"
              message="The product catalogue returned zero items."
            />
          )}
          {!loading && !error && featured.length > 0 && (
            <div className="grid grid-3">
              {featured.map((product) => (
                <ProductCard key={product.item_id} product={product} />
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
