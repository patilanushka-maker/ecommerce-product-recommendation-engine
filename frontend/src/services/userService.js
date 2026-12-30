import { apiGet } from './api';

export function fetchUsers({ skip = 0, limit = 50 } = {}) {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  });
  return apiGet(`/users?${params.toString()}`);
}
