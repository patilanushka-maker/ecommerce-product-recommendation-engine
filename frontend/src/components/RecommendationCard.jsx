import { Link } from 'react-router-dom';
import ProductImage from './ProductImage';

export default function RecommendationCard({ item, rank }) {
  const isLightGBM = item.score_type === 'lightgbm';
  const hasRankingScore = item.ranking_score !== null && item.ranking_score !== undefined;
  const hasFallbackScore = item.fallback_score !== null && item.fallback_score !== undefined;

  return (
    <article
      className="card rec-card rec-card-animated"
      style={{ '--stagger-index': Math.min(Math.max(rank - 1, 0), 8) }}
    >
      <div className="card-header">
        <span className="rank-pill">#{rank}</span>
        <span className={`badge ${isLightGBM ? 'badge-lgbm' : 'badge-pop'}`}>
          {isLightGBM ? 'LightGBM Ranker' : 'Popularity Fallback'}
        </span>
      </div>

      <Link
        to={`/products/${item.item_id}`}
        className="product-media-link"
        aria-label={`View details for ${item.title}`}
      >
        <ProductImage product={item} variant="card" />
      </Link>

      <div className="rec-meta-row">
        <span className="badge badge-category">{item.category || 'Uncategorized'}</span>
        <span className="item-id">{item.item_id}</span>
      </div>

      <h3 className="card-title">{item.title}</h3>
      <p className="card-brand">Brand: {item.brand || 'Unknown'}</p>

      <div className={`score-panel ${isLightGBM ? '' : 'score-panel-pop'}`}>
        {isLightGBM ? (
          <div>
            <span className="score-label">LightGBM Ranking Score</span>
            <strong className="score-value">
              {hasRankingScore ? Number(item.ranking_score).toFixed(4) : 'Not available'}
            </strong>
          </div>
        ) : (
          <div>
            <span className="score-label">Popularity Fallback Score</span>
            <strong className="score-value">
              {hasFallbackScore ? Number(item.fallback_score).toFixed(1) : 'Not available'}
            </strong>
          </div>
        )}
      </div>

      {Array.isArray(item.recommendation_sources) && item.recommendation_sources.length > 0 && (
        <div className="sources-row">
          <span className="sources-label">Sources:</span>
          <div className="sources-list">
            {item.recommendation_sources.map((src) => (
              <span key={src} className="source-chip">
                {src}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="card-footer">
        <span className="price">${Number(item.price).toFixed(2)}</span>
        <Link to={`/products/${item.item_id}`} className="btn btn-outline">
          Product Details
        </Link>
      </div>
    </article>
  );
}
