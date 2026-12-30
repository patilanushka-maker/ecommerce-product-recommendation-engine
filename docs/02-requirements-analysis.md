# 02 — Requirements Analysis

> **Status:** Planning Phase (Phase 1). All requirements below represent planned system capabilities.

## 1. Functional Requirements

| ID | Category | Requirement |
| :--- | :--- | :--- |
| FR-01 | Data Ingestion | Load user interaction logs (`events.csv`) and product catalog (`items.csv`) from CSV/Parquet/SQLite. |
| FR-02 | Data Validation | Enforce strict schemas, valid event types (`view`, `cart`, `purchase`), valid timestamps, referential integrity (`item_id` exists in catalog), missing-value checks, and duplicate detection. |
| FR-03 | Implicit Feedback | Map interaction events to configurable implicit weights (`view=1`, `cart=3`, `purchase=5`). |
| FR-04 | Chronological Splitting | Split interaction logs strictly by timestamp into Train, Validation, and Test sets with zero future leakage. |
| FR-05 | Feature Engineering | Compute user features, item features, and user-item cross features solely from historical (training) data relative to each split. |
| FR-06 | Candidate Generation | Generate candidates from 4 independent sources: item-item co-occurrence, TF-IDF content similarity, FAISS nearest-neighbor search, and popularity/category fallback. |
| FR-07 | Candidate Fusion | Merge candidate pools from all sources using configurable weights, normalizing scores and eliminating duplicate items. |
| FR-08 | ML Ranking | Train a LightGBM LambdaMART model on user-grouped positive/negative pairs optimizing NDCG@5 and NDCG@10, and serve inference separately from training. |
| FR-09 | Post-Processing | Apply category diversity limits, brand diversity limits, product filtering (e.g., excluding already-purchased or invalid items when configured), and epsilon-greedy exploration. |
| FR-10 | Cold-Start Support | Serve popularity/category-based fallback for unseen users and content/FAISS similarity for newly added items with no interaction history. |
| FR-11 | REST API | Serve `GET /health` and `GET /recommend` (accepting `user_id`, optional `recent_item`, `k`/count, and `epsilon`) via FastAPI, returning ranked product IDs, scores, and latency. |
| FR-12 | React Frontend | Provide a Home page (personalized recommendations), Product Details page (with similar items), and Recommendation Results page with loading and error states. |
| FR-13 | Evaluation | Compute `Recall@K`, `Precision@K`, `MAP@K`, and `NDCG@K` on held-out chronological splits, plus a bandit simulation comparing epsilon-greedy vs. greedy-only strategies. |

## 2. Non-Functional Requirements

| ID | Attribute | Target / Expectation |
| :--- | :--- | :--- |
| NFR-01 | Reproducibility | Fixed random seeds (`RANDOM_SEED=42`) for synthetic data generation, negative sampling, model training, and exploration simulation. |
| NFR-02 | Modularity | Clean separation of concerns across data, features, candidates, ranking, post-processing, evaluation, API, and frontend. |
| NFR-03 | Latency | Candidate retrieval + ranking + post-processing designed for low-latency online serving via precomputed features and FAISS indexes. |
| NFR-04 | Code Quality | PEP 8 compliance, type hints, docstrings, single-responsibility functions, and automated Pytest unit/integration tests. |
| NFR-05 | Privacy | Zero real customer PII; all user IDs are synthetic or anonymized identifiers. |
| NFR-06 | Integrity & Honesty | No fabricated metrics, no silent dropping of requirements, no unverified business lift claims. |
| NFR-07 | Maintainability | Synchronized technical documentation inside `docs/` for every implementation phase. |

## 3. Main User-Facing Features (Frontend)

1. **Home Page:** Allows selecting/entering a `user_id` (including cold-start/guest users) and displays personalized recommendations with product metadata and scores.
2. **Product Details Page:** Shows full product information (title, category, brand, price, description, tags) alongside a "Similar Products" rail powered by item-level similarity / `recent_item` context.
3. **Recommendation Results Page:** Displays the ranked recommendation list with controls for count (`k`) and exploration rate (`epsilon`), ranking scores, latency readout, and explicit loading/empty/error states.

## 4. Backend & ML Responsibilities

- **Offline Pipeline:** Data ingestion, validation, chronological splitting, feature store generation, co-occurrence matrix construction, TF-IDF vectorization, FAISS index building, LightGBM LambdaMART training, and offline evaluation/bandit simulation.
- **Online Serving:** Loading versioned artifacts (feature tables, FAISS index, co-occurrence lookup, trained LightGBM model) into memory at startup, executing candidate retrieval -> fusion -> ranking -> post-processing per request, and returning validated JSON responses.

## 5. Key DSA Concepts Involved

- **Hash Maps & Hash Sets:** O(1) average lookup for user histories, item metadata, candidate deduplication, and category/brand diversity counters.
- **Inverted Index / Sparse Matrices:** Efficient storage and dot-product similarity for TF-IDF text vectors and sparse item-item co-occurrence graphs.
- **Heaps / Priority Queues (`heapq`):** Top-K extraction in O(N log K) without sorting the entire catalog.
- **Approximate Nearest Neighbor (ANN) Search (FAISS):** Sub-linear or vectorized inner-product/L2 similarity search over dense/projected product embeddings.
- **Sorting & Grouping:** Chronological timestamp sorting (`O(N log N)`) and user-grouped ranking datasets for LambdaMART.

## 6. Security & Reliability Requirements

- **Input Validation:** Strict Pydantic query/path validation in FastAPI (`k` bounds, `epsilon` in `[0.0, 1.0]`, sanitized IDs).
- **API Error Handling:** Structured HTTP error responses (`400`, `404`, `422`, `500`) without leaking stack traces or internal file paths.
- **Safe File Handling:** Path resolution anchored to configured project directories to prevent path traversal; atomic/validated artifact reads.
- **Configuration & Env Protection:** All runtime paths and tuning parameters driven by environment variables (`.env` ignored by Git; `.env.example` committed with zero secrets).
- **Dataset & Artifact Validation:** Schema checks before pipeline execution and artifact integrity/compatibility checks (feature schema match) before model inference.
- **Response Validation:** Pydantic response models verifying non-null IDs, finite scores, and bounded list lengths before returning to clients.
