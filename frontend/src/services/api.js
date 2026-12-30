/**
 * Centralized HTTP client for communicating with the FastAPI backend.
 * Uses VITE_API_BASE_URL when set, defaulting to http://127.0.0.1:8000.
 */

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function apiGet(path) {
  const url = `${API_BASE_URL}${path}`;
  let response;
  try {
    response = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
  } catch {
    throw new ApiError(
      'Unable to reach the backend API. Please ensure the FastAPI server is running on http://127.0.0.1:8000.',
      0
    );
  }

  let data;
  try {
    data = await response.json();
  } catch {
    if (!response.ok) {
      throw new ApiError(`Request failed with status ${response.status}.`, response.status);
    }
    throw new ApiError('Received an invalid JSON response from the backend.', response.status);
  }

  if (!response.ok) {
    const detail =
      typeof data?.detail === 'string'
        ? data.detail
        : `Request failed with status ${response.status}.`;
    throw new ApiError(detail, response.status);
  }

  return data;
}

export function fetchHealth() {
  return apiGet('/health');
}
