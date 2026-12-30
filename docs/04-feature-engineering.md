# Feature Engineering Guide (Phase 5)

> **Status:** Implemented in `backend/src/recommender/features/` and executed via `backend/scripts/build_features.py`. All interaction-based features are computed strictly from **training data only** (`train_events.parquet`) to prevent data leakage.

## 1. Why Feature Engineering Matters

Raw event logs (`user_id, item_id, event, ts`) tell us *what happened*, one click at a time. Recommendation models and ranking algorithms need structured numeric summaries — called **features** — that describe:
1. **How active each user is** (`user_features.parquet`)
2. **How popular and engaging each product is** (`item_features.parquet`)
3. **How strongly a specific user interacted with a specific product** (`interaction_features.parquet`)

---

## 2. Concrete Example: From Raw Events to Features

Suppose user `U0001` (registered `2024-12-01`) has these training events (with training cutoff `2025-01-05`):
- `U0001` -> `I0001` (`view`, weight `1`)
- `U0001` -> `I0001` (`cart`, weight `3`)
- `U0001` -> `I0002` (`purchase`, weight `5`)

And user `U0003` has **zero** training events (a cold-start user).

### Resulting User Features (`user_features.py`)
| user_id | account_age_days | total_interactions | unique_products_interacted | total_views | total_carts | total_purchases | average_interaction_strength |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `U0001` | `35` | `3` | `2` | `1` | `1` | `1` | `3.0` (`(1+3+5)/3`) |
| `U0003` | `16` | `0` | `0` | `0` | `0` | `0` | `0.0` (cold-start preserved) |

### Resulting Interaction Features (`interaction_features.py`)
| user_id | item_id | interaction_count | interaction_strength | view_count | cart_count | purchase_count | last_interaction_timestamp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `U0001` | `I0001` | `2` | `4.0` (`1+3`) | `1` | `1` | `0` | `2025-01-01T10:05:00Z` |
| `U0001` | `I0002` | `1` | `5.0` | `0` | `0` | `1` | `2025-01-02T12:00:00Z` |

---

## 3. Feature Tables Explained

### A. User Features (`data/processed/user_features.parquet`)
- `user_id`, `age_group`, `location`, `registration_date`: Original user profile fields.
- `account_age_days`: Whole days between `registration_date` and the training reference date (`max(train_events.ts)` normalized to UTC date, `2025-03-04`). Using the training cutoff ensures zero future leakage.
- `total_interactions`, `unique_products_interacted`: Overall activity and browsing breadth.
- `total_views`, `total_carts`, `total_purchases`: Breakdown of user funnel behavior.
- `average_interaction_strength`: Mean `event_weight` across the user's training events (`0.0` for cold-start users).

### B. Product Features (`data/processed/item_features.parquet`)
- `item_id`, `title`, `category`, `brand`, `price`, `desc_text`, `tags`: Original product catalog fields preserved intact.
- `total_interactions`, `unique_users`: Popularity and reach across training shoppers.
- `total_views`, `total_carts`, `total_purchases`: Product-level conversion funnel counts.
- `average_interaction_strength`: Mean `event_weight` received by the product (`0.0` for cold-start products).

### C. Interaction Features (`data/processed/interaction_features.parquet`)
- `user_id`, `item_id`: Unique user-product pair observed in training.
- `interaction_count`, `interaction_strength`: Total events and weighted strength for this pair.
- `view_count`, `cart_count`, `purchase_count`: Exact event-type breakdown for this pair.
- `last_interaction_timestamp`: Most recent training timestamp for this pair.

---

## 4. Phase 6: Item-Item Co-Occurrence Candidate Generation

### What Is Item-Item Co-Occurrence?
Item-item co-occurrence captures *"shoppers who interacted with product A also interacted with product B."* Instead of building a huge dense matrix, we process one user's **unique** product history at a time and count how many distinct users interacted with each pair of products.

### Small Numerical Example
Suppose training data contains:
- `U1` -> `{A, B, C}`
- `U2` -> `{A, B}`
- `U3` -> `{A, C}`

1. **Unique users per product:** `users(A) = 3`, `users(B) = 2`, `users(C) = 2`.
2. **Co-occurrence counts:** `cooc(A, B) = 2`, `cooc(A, C) = 2`, `cooc(B, C) = 1`.
3. **Normalized cosine-style similarity:**
   $$\text{similarity}(A, B) = \frac{\text{cooc}(A, B)}{\sqrt{\text{users}(A) \times \text{users}(B)}} = \frac{2}{\sqrt{3 \times 2}} \approx 0.8165$$
   $$\text{similarity}(A, C) = \frac{2}{\sqrt{3 \times 2}} \approx 0.8165, \qquad \text{similarity}(B, C) = \frac{1}{\sqrt{2 \times 2}} = 0.5000$$
4. **Why normalize?** Raw co-occurrence counts unfairly favor globally popular items. Dividing by $\sqrt{\text{users}(A)\cdot\text{users}(B)}$ keeps every similarity score cleanly in $[0, 1]$. Self-similarity `(A, A)` is never created, and only the top `COOCCURRENCE_MAX_NEIGHBORS` (default `20`) neighbors per product are saved to `artifacts/features/item_cooccurrence.parquet`.

### How Candidates Are Generated for a User
For each product `src` in a user's training history (with interaction strength $s_{\text{src}}$), we look up its co-occurring neighbors `target` and accumulate:
$$\text{candidate\_score}(\text{target}) = \sum_{\text{src} \in \text{history}} s_{\text{src}} \times \text{similarity}(\text{src}, \text{target})$$

- **Why exclude previously interacted items?** Showing products a shopper already viewed or bought reduces discovery value; filtering them out with an $O(1)$ Python `set` ensures fresh recommendations.
- **Why training-only data?** Building co-occurrence pairs from validation or test events would leak future behavior into candidate generation and inflate offline evaluation scores.

## 5. Phase 7: Content-Based Recommendation Using TF-IDF

### What Is Content-Based Recommendation?
Content-based recommendation finds similar products by comparing their **text attributes** (`title`, `category`, `brand`, `desc_text`, `tags`) instead of relying on user click history.

### What TF-IDF Does & Why We Use Numerical Vectors
Computers cannot directly compare raw English sentences, so we convert each product's cleaned text into a sparse numerical vector using **TF-IDF** (`TfidfVectorizer`):
- **TF (Term Frequency):** Higher when a word appears in a product's text.
- **IDF (Inverse Document Frequency):** Lower for generic words appearing everywhere (like `"design"` or `"everyday"`) and higher for distinctive product terms (like `"wireless"`, `"headphones"`, `"yoga"`).

### Cosine Similarity (Simple Explanation & Example)
Once two products are represented as TF-IDF vectors $A$ and $B$, **cosine similarity** measures the angle between them:
$$\text{Similarity}(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}$$

- `1.0` means identical text direction (exact same words/weights).
- `0.0` means zero shared terms.
- **Practical Example:**
  - Product 1: *"Voltix Wireless Bluetooth Headphones audio wireless"*
  - Product 2: *"Voltix Wireless USB Speaker audio speaker"*
  - Product 3: *"Veloce Cotton Running Shoes casual"*
  - Product 1 shares `"voltix"`, `"wireless"`, and `"audio"` with Product 2 (high cosine similarity), while sharing zero distinctive words with Product 3 (near-zero similarity).

### Content-Based vs. Co-Occurrence & Solving Cold-Start Products
- **Co-occurrence (Phase 6)** learns *"shoppers who viewed A also viewed B"* — it requires past user interactions, so our `10` cold-start products had `0` co-occurrence neighbors (`190/200` products covered).
- **TF-IDF Content Similarity (Phase 7)** uses catalog metadata only — so **all `200/200` products** (including brand-new cold-start products with zero clicks!) immediately get top-20 similar neighbors and can be recommended right away.

## 6. Phase 8: FAISS Vector Indexing & Nearest-Neighbour Retrieval

### Why Introduce FAISS, TruncatedSVD, and L2 Normalization?
- **Why FAISS:** FAISS (`faiss-cpu`) is an industry-standard C++/SIMD library for fast vector similarity search. Even though our synthetic catalog has only 200 items, integrating FAISS establishes the exact vector-retrieval architecture used in large production e-commerce search engines.
- **Why `TruncatedSVD`:** FAISS indexes dense `float32` vectors, whereas TF-IDF outputs high-dimensional sparse matrices. `TruncatedSVD` projects our `(200, 177)` sparse TF-IDF matrix into compact `(200, 64)` dense vectors (`93.81%` explained variance preserved).
- **Why L2 Normalization:** Scaling every non-zero vector to unit length ($\|v\|_2 = 1$) makes the inner product equal to exact cosine similarity: $A \cdot B = \cos(A, B)$. Zero vectors remain all zeros (never producing `NaN`/`Inf`).
- **Why `IndexFlatIP`:** For 200 products, `faiss.IndexFlatIP` performs exact inner-product search deterministically with zero approximation tuning — avoiding unnecessary IVF/HNSW complexity.

### Sparse TF-IDF Similarity vs. FAISS Retrieval & Limitations
- **Sparse TF-IDF (Phase 7)** computes exact cosine similarity directly on all `177` lexical terms.
- **FAISS Retrieval (Phase 8)** searches over `64`-dimensional SVD-compressed dense vectors. On 5 sample products, FAISS achieved **`94.0%` average Top-10 overlap** with sparse TF-IDF.
- **Limitations:** Dimensionality reduction discards the remaining `~6.2%` of TF-IDF variance, so borderline rank-9/rank-10 neighbors can shift slightly. Additionally, a 200-product synthetic dataset verifies architectural correctness only — it **cannot** establish production-scale latency or throughput benchmarks.

### Retrieving Similar Products
```python
from recommender.candidates.faiss_index import load_faiss_artifacts
from recommender.candidates.faiss_candidate_retrieval import retrieve_similar_products

bundle = load_faiss_artifacts("artifacts/indexes")
neighbors_df = retrieve_similar_products("I0001", bundle, top_k=10)
```

## 7. Phase 9: Popularity-Based Recommendation Fallback

### What Are Popularity-Based Recommendations?
Popularity-based recommendations rank products by how frequently and strongly shoppers interacted with them during the **training period** (`train_events.parquet`). Using our existing implicit feedback weights (`view = 1`, `cart = 3`, `purchase = 5`):
$$\text{popularity\_score}(\text{item}) = \sum_{\text{training events on item}} \text{event\_weight}$$

All `200` catalogue products are included in `artifacts/features/product_popularity.parquet` (zero-interaction items receive `popularity_score = 0.0`), with ties broken deterministically by ascending `item_id`.

### Global vs. Category Popularity & Fallback Behaviour
- **Global Popularity (`global_rank`):** Ranks all products across the entire catalogue. Used directly for **cold-start users** (0 training interactions) and **unknown users**, because we should never assume a category preference when none has been observed.
- **Category Popularity (`category_rank`):** Ranks products within each category (`Books`, `Electronics`, `Fashion`, `Home and Kitchen`, `Sports`). For **warm users**, we rank their preferred categories by total training interaction strength, pull unseen popular items from those categories first (`category_popularity`), and fill any remaining slots from unseen global leaders (`global_popularity`).
- **Seen-Item Exclusion:** Products the user already interacted with during training are excluded so fallback slots still surface fresh items.

### Limitations of Popularity-Based Recommendations
- **Not personalized to individual taste:** Two cold-start users receive the exact same global list.
- **Popularity ≠ quality or relevance:** High interaction volume can reflect heavy exposure, discounts, or seasonal spikes rather than superior product quality or fit for a specific shopper.
- **Rich-get-richer bias:** Without diversity or exploration, popular items crowd out niche and newly listed products.

## 8. Phase 10: Hybrid Candidate Generation & Fusion

### Why Combine Multiple Candidate Generators?
Each candidate source solves a different blind spot:
- **Co-occurrence (`0.30`):** Captures collaborative *"shoppers who interacted with A also interacted with B"* patterns.
- **TF-IDF Content (`0.30`):** Captures exact lexical similarity and brings in cold-start products with zero clicks.
- **FAISS Retrieval (`0.20`):** Uses a user-history adapter over product-to-product `IndexFlatIP` dense vectors (`TruncatedSVD`). FAISS is a **product similarity source**, not a standalone user recommender, so it never invents preferences for cold-start users.
- **Popularity (`0.20`):** Supplies category-aware backfill for warm users and deterministic global fallback for cold-start/unknown users.

### Rank-Based Score Normalization & Merging Duplicates
Raw scores across sources are on incompatible scales (e.g. popularity `~100` vs. FAISS cosine `~0.8`). Instead of adding raw scores, each source deduplicates its own list, ranks candidates `1..N`, and assigns `normalized_rank_score = 1 / rank`. Missing items contribute `0.0`:
$$\text{hybrid\_score} = 0.30\,r_{\text{cooc}} + 0.30\,r_{\text{content}} + 0.20\,r_{\text{faiss}} + 0.20\,r_{\text{pop}}$$
Duplicates across sources merge into one row per `(user_id, item_id)` with `recommendation_sources` recording every contributing source.

### Candidate Generation vs. Final Ranking & Limitations
- **Candidate generation (Phases 6–10)** is recall-oriented: it narrows the catalogue to a compact pool of plausible unseen items (`max_candidates = 20`).
- **Final ranking (upcoming ML phase)** will use richer user, item, and cross features with LightGBM LambdaMART to learn optimal ordering from data rather than fixed heuristic weights.
- **Limitations:** Current fusion uses static heuristic weights (`0.30/0.30/0.20/0.20`) and does not yet apply diversity caps or exploration.

## 9. Phase 11: Ranking Feature Engineering & Leakage-Safe Dataset Preparation

> **Scope Note:** Phase 11 prepares leakage-safe ranking datasets (`ranking_train.parquet`, `ranking_validation.parquet`, and `ranking_feature_manifest.json`) for future LightGBM LambdaMART training. It does **not** train a ranking model.

### Temporal Boundaries & Leakage Prevention
To prevent future interactions from leaking into ranking features, every candidate generator and feature table is rebuilt strictly from events occurring **before** each dataset's label window (`test_events.parquet` is never touched):

- **Training Ranking Dataset (`ranking_train.parquet`, `7,600` rows, `380` users):**
  - Feature history (earlier 75% of `train_events`, `4,200` events): `2025-01-01T00:16:10Z` -> `2025-02-17T13:42:07Z`
  - Relevance label window (later 25% of `train_events`, `1,400` events): `2025-02-17T13:47:23Z` -> `2025-03-04T10:31:57Z`
- **Validation Ranking Dataset (`ranking_validation.parquet`, `6,960` rows, `348` users):**
  - Feature history (full `train_events`, `5,600` events): `2025-01-01T00:16:10Z` -> `2025-03-04T10:31:57Z`
  - Relevance label window (full `validation_events`, `1,200` events): `2025-03-04T10:51:29Z` -> `2025-03-18T01:22:37Z`

### 28 Numerical Ranking Features & Graded Relevance Labels
- **User features (6):** `user_total_interactions`, `user_total_views`, `user_total_carts`, `user_total_purchases`, `user_unique_products`, `user_avg_interaction_strength`.
- **Product features (7):** `item_price`, `item_total_interactions`, `item_view_count`, `item_cart_count`, `item_purchase_count`, `item_unique_users`, `item_popularity_score`.
- **User-product features (6):** `up_prev_interaction_count`, `up_prev_interaction_strength`, `up_prev_views`, `up_prev_carts`, `up_prev_purchases`, `up_previously_interacted` (always `0` for unseen candidates, verified by validator).
- **Candidate-source features (6):** `cooccurrence_rank_score`, `content_rank_score`, `faiss_rank_score`, `popularity_rank_score`, `hybrid_score`, `num_contributing_sources`.
- **Category preference features (3):** `user_category_interaction_count`, `user_category_purchase_count`, `is_user_top_category`.
- **Relevance Labels (`relevance_label`):** Strongest event observed in the future window: `0` (none), `1` (view), `2` (cart without purchase), `3` (purchase).
- **Feature Manifest:** `artifacts/features/ranking_feature_manifest.json` records exact feature names, dtypes, temporal boundaries, counts, label distributions, and seed (`42`).
- **Dataset Limitations:** Because unseen candidates have naturally sparse future hits (`~4.4%–4.5%` positive rate), class imbalance is expected and will be handled by listwise LambdaMART ranking in Phase 12.

## 10. How to Build and Verify Phases 5–11

```powershell
# Phase 5: Build, validate, save, and summarize feature tables
backend\.venv\Scripts\python.exe backend\scripts\build_features.py

# Phase 6: Build item-item co-occurrence artifact and test sample candidates
backend\.venv\Scripts\python.exe backend\scripts\build_cooccurrence.py

# Phase 7: Build TF-IDF content similarity artifacts and test sample candidates
backend\.venv\Scripts\python.exe backend\scripts\build_content_similarity.py

# Phase 8: Project TF-IDF vectors, build FAISS IndexFlatIP, and compare vs. sparse TF-IDF
backend\.venv\Scripts\python.exe backend\scripts\build_faiss_index.py

# Phase 9: Build global/category popularity artifact and test fallback candidates
backend\.venv\Scripts\python.exe backend\scripts\build_popularity.py

# Phase 10: Run hybrid candidate fusion for 6 sample users and save sample artifact
backend\.venv\Scripts\python.exe backend\scripts\build_hybrid_candidates.py

# Phase 11: Build leakage-safe ranking train & validation datasets + feature manifest
backend\.venv\Scripts\python.exe backend\scripts\build_ranking_dataset.py

# Run all backend unit tests
backend\.venv\Scripts\pytest.exe backend\tests -c backend\pytest.ini
```
