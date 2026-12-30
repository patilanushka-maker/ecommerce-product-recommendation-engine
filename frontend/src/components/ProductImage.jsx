import { useEffect, useState } from 'react';
import {
  DEFAULT_FALLBACK_IMAGE,
  getCategoryFallbackImage,
  getProductImage,
  getProductImageAlt,
} from '../utils/productImages';

export default function ProductImage({ product, variant = 'card', eager = false }) {
  const primarySrc = getProductImage(product);
  const categoryFallback = getCategoryFallbackImage(product?.category);
  const [src, setSrc] = useState(primarySrc);

  useEffect(() => {
    setSrc(primarySrc);
  }, [primarySrc]);

  function handleError() {
    if (src !== categoryFallback) {
      setSrc(categoryFallback);
    } else if (src !== DEFAULT_FALLBACK_IMAGE) {
      setSrc(DEFAULT_FALLBACK_IMAGE);
    }
  }

  return (
    <div className={`product-media product-media-${variant}`}>
      <img
        src={src}
        alt={getProductImageAlt(product)}
        className="product-media-img"
        loading={eager ? 'eager' : 'lazy'}
        decoding="async"
        onError={handleError}
      />
    </div>
  );
}
