import { apiGet } from './api';

export function fetchProducts({ skip = 0, limit = 20 } = {}) {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  });
  return apiGet(`/items?${params.toString()}`);
}

export function fetchProductById(itemId) {
  const cleanId = encodeURIComponent(String(itemId || '').trim());
  return apiGet(`/items/${cleanId}`);
}
