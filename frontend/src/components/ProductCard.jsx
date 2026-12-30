import { Link } from 'react-router-dom';
import ProductImage from './ProductImage';

export default function ProductCard({ product }) {
  return (
    <article className="card product-card">
      <Link
        to={`/products/${product.item_id}`}
        className="product-media-link"
        aria-label={`View details for ${product.title}`}
      >
        <ProductImage product={product} variant="card" />
      </Link>

      <div className="card-header">
        <span className="badge badge-category">{product.category || 'Uncategorized'}</span>
        <span className="item-id">{product.item_id}</span>
      </div>

      <h3 className="card-title">{product.title}</h3>
      <p className="card-brand">Brand: {product.brand || 'Unknown'}</p>

      <div className="card-footer">
        <span className="price">${Number(product.price).toFixed(2)}</span>
        <Link to={`/products/${product.item_id}`} className="btn btn-outline">
          View Details
        </Link>
      </div>
    </article>
  );
}
