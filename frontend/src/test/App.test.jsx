import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import ProductImage from '../components/ProductImage';
import RecommendationCard from '../components/RecommendationCard';
import {
  CATEGORY_FALLBACK_IMAGES,
  DEFAULT_FALLBACK_IMAGE,
  PRODUCT_IMAGE_BY_ID,
  getProductImage,
} from '../utils/productImages';

function mockJsonResponse(body, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Navigation and Home', () => {
  it('renders all main navigation links and loads featured products', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((url) => {
        if (String(url).includes('/health')) {
          return mockJsonResponse({ status: 'ok', app_name: 'API', service_ready: true });
        }
        return mockJsonResponse({
          total: 1,
          skip: 0,
          limit: 6,
          items: [
            {
              item_id: 'I0001',
              title: 'Kinetix Wireless Headphones',
              category: 'Electronics',
              brand: 'Kinetix',
              price: 66.93,
            },
          ],
        });
      })
    );

    render(
      <MemoryRouter initialEntries={['/']}>
        <App />
      </MemoryRouter>
    );

    expect(screen.getByRole('link', { name: 'Home' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Products' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Recommendations' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Users' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'About Project' })).toBeInTheDocument();

    expect(await screen.findByText('Kinetix Wireless Headphones')).toBeInTheDocument();
  });
});

describe('RecommendationCard score semantics', () => {
  it('displays LightGBM ranking_score and Popularity fallback_score distinctly without zeroing nulls', () => {
    const lgbmItem = {
      item_id: 'I0129',
      title: 'Mystery Novel',
      category: 'Books',
      brand: 'InkWell',
      price: 14.25,
      score_type: 'lightgbm',
      ranking_score: 0.1191,
      fallback_score: null,
      recommendation_sources: ['cooccurrence', 'faiss'],
    };
    const popItem = {
      item_id: 'I0150',
      title: 'Trekking Poles',
      category: 'Sports',
      brand: 'StridePro',
      price: 132.53,
      score_type: 'popularity',
      ranking_score: null,
      fallback_score: 83.0,
      recommendation_sources: ['category_popularity'],
    };

    render(
      <MemoryRouter>
        <RecommendationCard item={lgbmItem} rank={1} />
        <RecommendationCard item={popItem} rank={2} />
      </MemoryRouter>
    );

    expect(screen.getByText('LightGBM Ranker')).toBeInTheDocument();
    expect(screen.getByText('0.1191')).toBeInTheDocument();
    expect(screen.getByText('Popularity Fallback')).toBeInTheDocument();
    expect(screen.getByText('83.0')).toBeInTheDocument();
    expect(screen.getByText('cooccurrence')).toBeInTheDocument();
    expect(screen.getByText('category_popularity')).toBeInTheDocument();
  });
});

describe('Products, ProductDetails, Recommendations, Users, Errors & Empty States', () => {
  it('loads ProductDetails and displays error on 404', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((url) => {
        if (String(url).includes('/items/I9999')) {
          return mockJsonResponse({ detail: "Product 'I9999' not found." }, 404);
        }
        return mockJsonResponse({
          item_id: 'I0001',
          title: 'Test Headphones',
          category: 'Electronics',
          brand: 'Kinetix',
          price: 59.99,
          desc_text: 'Clear sound.',
          tags: 'audio wireless',
        });
      })
    );

    const { unmount } = render(
      <MemoryRouter initialEntries={['/products/I0001']}>
        <App />
      </MemoryRouter>
    );
    expect(await screen.findByText('Test Headphones')).toBeInTheDocument();
    expect(screen.getByText('Clear sound.')).toBeInTheDocument();
    unmount();

    render(
      <MemoryRouter initialEntries={['/products/I9999']}>
        <App />
      </MemoryRouter>
    );
    expect(await screen.findByText("Product 'I9999' not found.")).toBeInTheDocument();
  });

  it('requests recommendations and displays metadata, scores, and empty state', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((url) => {
        if (String(url).includes('/users')) {
          return mockJsonResponse({ total: 1, skip: 0, limit: 50, users: [{ user_id: 'U0001' }] });
        }
        return mockJsonResponse({
          user_id: 'U0001',
          candidate_count: 20,
          recommendation_count: 1,
          is_cold_start: false,
          latency_ms: 42.5,
          recommendations: [
            {
              item_id: 'I0129',
              title: 'Mystery Novel',
              category: 'Books',
              brand: 'InkWell',
              price: 14.25,
              score_type: 'lightgbm',
              ranking_score: 0.1191,
              fallback_score: null,
              recommendation_sources: ['cooccurrence'],
            },
          ],
        });
      })
    );

    render(
      <MemoryRouter initialEntries={['/recommendations?user=U0001']}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText('Mystery Novel')).toBeInTheDocument();
    expect(screen.getByText('42.5 ms')).toBeInTheDocument();
    expect(screen.getByText('Warm (Has History)')).toBeInTheDocument();
  });

  it('loads synthetic users and navigates to Recommendations on selection', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((url) => {
        if (String(url).includes('/users')) {
          return mockJsonResponse({
            total: 1,
            skip: 0,
            limit: 20,
            users: [
              {
                user_id: 'U0081',
                age_group: '25-34',
                location: 'Mumbai',
                registration_date: '2024-10-01',
              },
            ],
          });
        }
        return mockJsonResponse({
          user_id: 'U0081',
          candidate_count: 20,
          recommendation_count: 0,
          is_cold_start: true,
          latency_ms: 12.0,
          recommendations: [],
        });
      })
    );

    render(
      <MemoryRouter initialEntries={['/users']}>
        <App />
      </MemoryRouter>
    );

    const viewBtn = await screen.findByRole('button', { name: 'View Recommendations' });
    fireEvent.click(viewBtn);

    await waitFor(() => {
      expect(screen.getByText('No recommendations returned')).toBeInTheDocument();
    });
  });

  it('handles network failure cleanly on Products page', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new Error('Network down'))));

    render(
      <MemoryRouter initialEntries={['/products']}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(screen.getByText(/Unable to reach the backend API/i)).toBeInTheDocument();
  });

  it('sends updated top_n and max_per_category query parameters from Recommendations controls', async () => {
    const fetchMock = vi.fn((url) => {
      if (String(url).includes('/users')) {
        return mockJsonResponse({ total: 1, skip: 0, limit: 50, users: [{ user_id: 'U0001' }] });
      }
      return mockJsonResponse({
        user_id: 'U0001',
        candidate_count: 20,
        recommendation_count: 1,
        is_cold_start: false,
        latency_ms: 25.0,
        recommendations: [
          {
            item_id: 'I0129',
            title: 'Mystery Novel',
            category: 'Books',
            brand: 'InkWell',
            price: 14.25,
            score_type: 'lightgbm',
            ranking_score: 0.1191,
            fallback_score: null,
            recommendation_sources: ['cooccurrence'],
          },
        ],
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <MemoryRouter initialEntries={['/recommendations?user=U0001']}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText('Mystery Novel')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Recommendations (top_n)'), { target: { value: '4' } });
    fireEvent.change(screen.getByLabelText('Max Per Category'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Get Recommendations' }));

    await waitFor(() => {
      const urls = fetchMock.mock.calls.map((c) => String(c[0]));
      expect(urls.some((u) => u.includes('/recommend/U0001?top_n=4&max_per_category=2'))).toBe(true);
    });
  });

  it('renders Not available instead of zero when a recommendation score is null', () => {
    const nullScoreItem = {
      item_id: 'I0199',
      title: 'Missing Score Item',
      category: 'Electronics',
      brand: 'Kinetix',
      price: 49.99,
      score_type: 'lightgbm',
      ranking_score: null,
      fallback_score: null,
      recommendation_sources: ['content'],
    };

    render(
      <MemoryRouter>
        <RecommendationCard item={nullScoreItem} rank={1} />
      </MemoryRouter>
    );

    expect(screen.getByText('Not available')).toBeInTheDocument();
  });

  it('handles malformed JSON API responses cleanly without crashing', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve({
          ok: true,
          status: 200,
          json: () => Promise.reject(new SyntaxError('Unexpected token')),
        })
      )
    );

    render(
      <MemoryRouter initialEntries={['/products']}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(screen.getByText(/invalid JSON response/i)).toBeInTheDocument();
  });

  it('paginates Products catalogue using skip and limit parameters', async () => {
    const fetchMock = vi.fn((url) => {
      if (String(url).includes('skip=12')) {
        return mockJsonResponse({
          total: 24,
          skip: 12,
          limit: 12,
          items: [
            {
              item_id: 'I0013',
              title: 'Page Two Product',
              category: 'Fashion',
              brand: 'Nordic',
              price: 39.5,
            },
          ],
        });
      }
      return mockJsonResponse({
        total: 24,
        skip: 0,
        limit: 12,
        items: [
          {
            item_id: 'I0001',
            title: 'Page One Product',
            category: 'Electronics',
            brand: 'Kinetix',
            price: 66.93,
          },
        ],
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <MemoryRouter initialEntries={['/products']}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText('Page One Product')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(await screen.findByText('Page Two Product')).toBeInTheDocument();
  });

  it('maps known product IDs to local assets, uses category fallback for unknown IDs, and falls back on image error', () => {
    expect(Object.keys(PRODUCT_IMAGE_BY_ID)).toHaveLength(200);
    expect(getProductImage({ item_id: 'I0001', category: 'Electronics' })).toBe(
      '/images/products/electronics-wireless-headphones.svg'
    );
    expect(getProductImage({ item_id: 'I9999', category: 'Sports' })).toBe(
      CATEGORY_FALLBACK_IMAGES.Sports
    );
    expect(getProductImage({ item_id: 'I9999', category: 'UnknownCategory' })).toBe(
      DEFAULT_FALLBACK_IMAGE
    );

    render(
      <ProductImage
        product={{
          item_id: 'I0001',
          title: 'Kinetix Ultra Wireless Headphones 5',
          brand: 'Kinetix',
          category: 'Electronics',
        }}
      />
    );

    const img = screen.getByRole('img', {
      name: 'Kinetix Ultra Wireless Headphones 5 by Kinetix (Electronics)',
    });
    expect(img).toHaveAttribute('src', '/images/products/electronics-wireless-headphones.svg');

    // Simulate broken primary image -> falls back to category fallback
    fireEvent.error(img);
    expect(img).toHaveAttribute('src', CATEGORY_FALLBACK_IMAGES.Electronics);

    // Simulate broken category fallback -> falls back to generic default
    fireEvent.error(img);
    expect(img).toHaveAttribute('src', DEFAULT_FALLBACK_IMAGE);
  });
});
