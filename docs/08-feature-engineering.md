# 08 — Feature Engineering

> **Status:** Planning Phase (Phase 1). Defines the planned feature groups, formulas, storage format, and leakage safeguards.

## 1. Feature Store Design

Features are separated into three logical groups:
1. **User Features (`artifacts/features/user_features.parquet`)** — Precomputed offline per `user_id` from historical interactions.
2. **Item Features (`artifacts/features/item_features.parquet`)** — Precomputed offline per `item_id` from catalog metadata and historical interactions.
3. **User-Item Cross Features (Computed on-the-fly during training pair generation and online ranking)** — Capture interaction affinity between a specific `(user_id, item_id)` pair.

A companion `feature_manifest.json` records the exact ordered list of feature names and dtypes so offline training and online inference are guaranteed to use identical feature columns.

## 2. User Features

| Feature | Definition | Cold-Start Default |
| :--- | :--- | :--- |
| `user_interaction_count` | Total count of historical events (`view`, `cart`, `purchase`) | `0` |
| `user_total_score` | Sum of implicit feedback weights (`view=1, cart=3, purchase=5`) | `0.0` |
| `user_last_ts` | Timestamp of the user's most recent interaction | `None` / sentinel |
| `user_recency_hours` | `(reference_ts - user_last_ts) / 3600` | High sentinel (e.g., max window) |
| `user_avg_order_value` | Mean `price` of items purchased by the user (fallback to viewed/carted mean if no purchases) | Global median price |
| `user_preferred_categories` | Top categories ranked by user's implicit score share | Empty map `{}` |
| `user_preferred_brands` | Top brands ranked by user's implicit score share | Empty map `{}` |

## 3. Item Features

| Feature | Definition | Cold-Start Default |
| :--- | :--- | :--- |
| `item_interaction_count` | Total historical events received by the item | `0` |
| `item_popularity_score` | Weighted sum of implicit feedback scores across all users (plus log-scaled variant) | `0.0` |
| `item_view_count` / `cart_count` / `purchase_count` | Per-event-type counts | `0` |
| `item_cart_to_view_rate` | Smoothed `(cart_count + alpha) / (view_count + beta)` | Category prior |
| `item_purchase_to_view_rate` | Smoothed `(purchase_count + alpha) / (view_count + beta)` | Category prior |
| `item_price` | Raw numeric price from `items.csv` | Required field |
| `item_price_bucket` | Quantile or domain-based price tier (e.g., `0..4`: budget to premium) | Computed from catalog |
| `item_text_embedding` | TF-IDF sparse vector + TruncatedSVD dense vector (stored in `artifacts/indexes/`) | Computed from `title + tags` |

## 4. User-Item Cross Features

| Feature | Definition |
| :--- | :--- |
| `ui_cooccurrence_score` | Aggregated normalized co-occurrence between candidate `item_id` and user's recent interacted items |
| `ui_tfidf_similarity` | Cosine similarity between candidate item's TF-IDF vector and user's profile vector (weighted mean of recent items) |
| `ui_faiss_similarity` | Inner-product similarity from FAISS index against user's recent item / profile embedding |
| `ui_popularity_score` | Candidate item's normalized global & category popularity score |
| `ui_fused_candidate_score` | Weighted fusion score from the candidate generation stage |
| `ui_price_diff` | `item_price - user_avg_order_value` |
| `ui_price_ratio` | `item_price / max(user_avg_order_value, 1e-6)` |
| `ui_category_affinity` | User's historical score share in candidate item's `category` |
| `ui_brand_affinity` | User's historical score share in candidate item's `brand` |
| `ui_previously_viewed` | Binary indicator whether user viewed this item previously |

## 5. Leakage & Skew Prevention

- **Point-in-time correctness:** All aggregates (`user_recency_hours`, popularity, conversion rates) are computed strictly relative to the split cutoff timestamp `reference_ts = max(train.ts)`.
- **Laplace/Bayesian smoothing:** Conversion rates use smoothing priors (`alpha`, `beta`) to prevent noisy `1.0` conversion rates on items with 1 view and 1 purchase.
- **Single feature assembly function:** Both training dataset construction and online serving call the same `build_user_item_features()` function so feature semantics never diverge.
