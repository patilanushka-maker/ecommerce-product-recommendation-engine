import { apiGet } from './api';

export function fetchRecommendations({ userId, topN = 10, maxPerCategory = 3 }) {
  const cleanId = encodeURIComponent(String(userId || '').trim());
  const params = new URLSearchParams({
    top_n: String(topN),
  });
  if (maxPerCategory !== '' && maxPerCategory !== null && maxPerCategory !== undefined) {
    params.set('max_per_category', String(maxPerCategory));
  }
  return apiGet(`/recommend/${cleanId}?${params.toString()}`);
}
