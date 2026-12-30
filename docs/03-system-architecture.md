# 03 — System Architecture

> **Status:** Planning Phase (Phase 1). Architectural blueprint for upcoming implementation phases.

## 1. High-Level Pipeline Architecture

The system follows a classic **offline training + online serving** multi-stage recommendation architecture:

```mermaid
flowchart TD
    A[Data Ingestion<br/>events.csv, items.csv] --> B[Data Validation & Preprocessing<br/>Schema checks, cleaning, chronological split]
    B --> C[Implicit Feedback Generation<br/>view=1, cart=3, purchase=5]
    C --> D[Feature Engineering / Feature Store<br/>User, Item, User-Item features]
    D --> E[Candidate Generation<br/>Co-occurrence, TF-IDF, FAISS, Popularity]
    E --> F[Candidate Fusion<br/>Weighted merge & deduplication]
    F --> G[Machine Learning Ranking<br/>LightGBM LambdaMART]
    G --> H[Post-Processing<br/>Category/Brand diversity, filtering, Epsilon-Greedy]
    H --> I[FastAPI Recommendation Service<br/>GET /health, GET /recommend]
    I --> J[React Frontend<br/>Home, Product Details, Results]
    H --> K[Evaluation & Analytics<br/>Recall@K, Precision@K, MAP@K, NDCG@K, Bandit Sim]
```

## 2. Offline vs. Online Boundary

Separating heavy offline computation from fast online inference keeps API latency low and prevents training/serving skew.

### Offline Pipeline (Batch Scripts in `backend/scripts/`)
1. **Ingest & Validate:** Read raw CSVs, validate schemas, remove invalid rows, persist cleaned tables to Parquet/SQLite.
2. **Chronological Split:** Partition events into `train`, `val`, and `test` windows by timestamp.
3. **Build Feature Store:** Compute user and item aggregates strictly from `train` (and `train + val` for final model) and save to `artifacts/features/`.
4. **Build Retrieval Artifacts:**
   - Compute item-item co-occurrence table -> `artifacts/indexes/`
   - Fit TF-IDF vectorizer & product text matrix -> `artifacts/indexes/`
   - Build FAISS index over product vectors -> `artifacts/indexes/`
   - Compute global & per-category popularity rankings -> `artifacts/features/`
5. **Train Ranker:** Construct user-grouped positive/negative pairs, compute user-item features, train LightGBM LambdaMART, and save model + feature manifest to `artifacts/models/`.
6. **Evaluate:** Run offline ranking metrics and epsilon-greedy vs. greedy bandit simulation, writing reports to `artifacts/evaluation/`.

### Online Serving (FastAPI in `backend/api/` + `backend/src/recommender/services/`)
1. **Startup:** Load precomputed artifacts (item catalog, user/item feature stores, co-occurrence map, TF-IDF/FAISS index, LightGBM booster, feature schema) once into memory via a service container.
2. **Request (`GET /recommend`):**
   - Validate query parameters (`user_id`, `recent_item`, `k`, `epsilon`).
   - Check if `user_id` is known or cold-start.
   - Retrieve candidate pools from enabled generators (falling back to popularity/category or `recent_item` similarity for cold-start).
   - Fuse & deduplicate candidates into a bounded candidate pool (e.g., top 100–200 items).
   - Assemble feature vectors matching the saved training feature manifest.
   - Score candidates with LightGBM LambdaMART.
   - Apply post-processing (filtering, category/brand diversity caps, epsilon-greedy exploration) to produce final top-`k`.
   - Measure elapsed time and return validated JSON response.

## 3. Component Responsibilities

| Layer | Responsibility | Key Artifacts / Outputs |
| :--- | :--- | :--- |
| **Data Layer** (`data/`) | Ingestion, schema enforcement, cleaning, implicit feedback weighting, chronological splitting | Cleaned Parquet/SQLite tables (`train`, `val`, `test`, `items`) |
| **Feature Store** (`features/`) | Leakage-free user, item, and user-item feature computation and lookup | User/item Parquet feature tables & feature schema JSON |
| **Candidate Generation** (`candidates/`) | Fast recall-oriented retrieval from 4 complementary signals + weighted fusion | Co-occurrence map, TF-IDF artifacts, FAISS index, fused candidate list |
| **Ranking** (`ranking/`) | Training dataset construction, negative sampling, LightGBM LambdaMART training & inference | Saved LightGBM model + feature metadata |
| **Post-Processing** (`postprocessing/`) | Business rules, category/brand diversity limits, eligibility filtering, epsilon-greedy exploration | Final ordered top-K recommendations |
| **Evaluation** (`evaluation/`) | Ranking metrics (`Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`) and bandit simulation | JSON/CSV evaluation reports |
| **API Layer** (`backend/api/`) | HTTP routing, Pydantic request/response validation, CORS, error handling, latency instrumentation | OpenAPI docs, `/health`, `/recommend` |
| **Frontend** (`frontend/`) | React SPA consuming the FastAPI service for product discovery and inspection | Home, Product Details, and Results views |

## 5. Phase 13: Recommendation Post-Processing (Implemented)

Implemented in `backend/src/recommender/postprocessing/recommendation_postprocessor.py` (`postprocess_recommendations`, `PostprocessingConfig`, `POSTPROCESSED_COLUMNS`).

- **Purpose:** Converts raw model-ranked candidates into clean, diverse, catalogue-verified top-N recommendations ready for downstream serving.
- **Processing Sequence:**
  1. Validate inputs (`user_id`, `top_n >= 1`, `max_per_category >= 1`, unique catalogue `item_id`s, numeric finite `ranking_score`).
  2. Filter out invalid product IDs not in `items.csv` (no invented stock/availability fields).
  3. Exclude previously interacted products using the supplied historical interaction snapshot.
  4. Sort deterministically by descending `ranking_score` and ascending `item_id`, deduplicating while keeping the highest-scoring occurrence.
  5. Apply category diversity (`max_per_category`, safely handling missing category values without inventing labels) and top-N truncation.
  6. Backfill remaining slots (if `< top_n`) using Phase 9's `generate_popularity_candidates()`, excluding seen and already-selected items while respecting category diversity.
- **Output Columns:** `user_id`, `item_id`, `ranking_score`, `fallback_score`, `score_type` (`"lightgbm"` or `"popularity"`), `title`, `category`, `brand`, `price`, `recommendation_sources`. Primary ranked rows preserve their LightGBM `ranking_score` (`fallback_score = NaN`); popularity fallback rows store their raw popularity score in `fallback_score` (`ranking_score = NaN`) so the two score scales are never conflated.
- **Current Limitations (Planned for Later Phases):** Brand diversity limits and epsilon-greedy exploration are not yet enabled.

## 6. Phase 14: Unified Recommendation Service (Implemented)

Implemented in `backend/src/recommender/services/recommendation_service.py` (`RecommendationService`, `RecommendationResponse`).

- **Purpose:** Connects Phases 10–13 into a single reusable in-memory Python service (`RecommendationService.from_artifacts()`) holding the preloaded LightGBM booster, catalogue, historical training data, and retrieval indexes (zero model reloading per request).
- **Online Inference Pipeline:**
  `user_id + historical snapshot` -> `generate_hybrid_candidates()` -> `build_ranking_features()` (exact 28 numerical features, zero future/test data) -> `predict_ranking_scores()` (Phase 12 booster) -> `postprocess_recommendations()` (Phase 13 filtering, diversity, top-N, and separated-score popularity fallback).
- **Boundary with Future FastAPI Layer:** `RecommendationService` is pure Python with zero HTTP/FastAPI dependencies; FastAPI routes inject the singleton `RecommendationService` instance via lifespan state.

## 7. Phase 15: FastAPI REST Backend (Implemented)

Implemented under `backend/api/` (`main.py`, `dependencies.py`, `routes/`, `schemas/`).

- **Lifespan Initialization:** Initializes `RecommendationService.from_artifacts()` and loads `users.csv` once on startup; gracefully degrades `/health` (`status="degraded"`) and returns `503` if artifacts are missing.
- **Implemented Endpoints:**
  - `GET /health` — Safe service status (no internal paths or secrets).
  - `GET /recommend/{user_id}?top_n=10&max_per_category=3` — Calls `RecommendationService.recommend_with_details()`, converts unavailable `NaN` scores to JSON `null`, and returns validated `RecommendationAPIResponse`.
  - `GET /items?skip=0&limit=20` & `GET /items/{item_id}` — Paginated catalogue and individual product lookup (`404` for unknown IDs).
  - `GET /users?skip=0&limit=50` — Paginated synthetic user listing (no PII).
- **CORS & Error Handling:** Restricted to configured local origins (`CORS_ALLOWED_ORIGINS`, default `http://localhost:5173`, `http://127.0.0.1:5173`), with safe `400`/`404`/`422`/`500`/`503` JSON responses.
- **Swagger / OpenAPI Docs:** Available at `http://127.0.0.1:8000/docs` when running locally.

## 8. Phase 16: React E-Commerce Frontend (Implemented)

Implemented under `frontend/src/` using React, Vite, React Router, JavaScript, and CSS.

- **Pages (`frontend/src/pages/`):**
  - `Home.jsx` — Landing overview, live backend health badge, and featured products from `GET /items`.
  - `Products.jsx` — Paginated catalogue browser (`GET /items?skip=&limit=`) with reusable `ProductCard`s.
  - `ProductDetails.jsx` — Individual product view (`GET /items/{item_id}`) with 404 error handling.
  - `Recommendations.jsx` — Interactive recommendation workbench (`user_id`, `top_n`, `max_per_category`, quick warm/cold/unknown presets, latency & metadata bar, and `RecommendationCard` displaying LightGBM `ranking_score` vs. Popularity `fallback_score` distinctly without zeroing nulls).
  - `Users.jsx` — Paginated synthetic user directory (`GET /users`) with one-click navigation to `/recommendations?user=<id>`.
  - `AboutProject.jsx` — Full architecture, pipeline, tech stack, and synthetic-data disclosure.
  - `NotFound.jsx` — Clean 404 fallback page.
- **API Integration (`frontend/src/services/`):** Centralized `api.js` (`VITE_API_BASE_URL`, default `http://127.0.0.1:8000`) plus `productService.js`, `recommendationService.js`, and `userService.js`.

## 9. Phase 17: End-to-End Integration & Testing (Verified)

- **Live Full-Stack Connectivity:** Verified FastAPI (`http://127.0.0.1:8000`) and Vite (`http://127.0.0.1:5173`) running concurrently with CORS (`Access-Control-Allow-Origin: http://127.0.0.1:5173`) and `GET /health` reporting `service_ready: true`.
- **Verified Live Data Flows:**
  - Catalogue pagination (`GET /items?skip=0&limit=12`, `skip=12&limit=12`, 200 total items), item details (`GET /items/I0001`), and clean 404 (`GET /items/I9999`).
  - Synthetic user listing (`GET /users?skip=0&limit=50`, 500 total users).
  - Warm (`U0001`), cold-start (`U0081`), and unknown (`U9999`) recommendations, custom `top_n=4&max_per_category=2` enforcement, separated score semantics (`lightgbm` vs. `popularity`, zero `NaN`/`Infinity` in JSON), and safe `422` validation errors without stack traces or filesystem paths.
- **Test Suites & Security:** `146` backend Pytest tests passed, `10` frontend Vitest integration tests passed, Vite production build succeeded, and `npm audit --omit=dev` reported `0` production vulnerabilities.

## 10. Phase 18: Offline Recommendation Evaluation (Implemented)

Implemented under `backend/src/recommender/evaluation/` (`evaluation_labels.py`, `evaluation_metrics.py`, `evaluation_runner.py`, `evaluation_report.py`).

- **Strict Three-Stage Separation:**
  1. **Historical Inputs:** Loads only `train_events.parquet` (cutoff `2025-03-04T10:31:57Z`), `items.csv`, `users.csv`, training-derived retrieval artifacts, and the pre-trained Phase 12 LightGBM model. Test events are never passed into any candidate generator, feature builder, popularity table, or trainer.
  2. **Test Ground Truth (`unseen_item_recommendation`):** Independently loads `test_events.parquet` (`2025-03-18T01:22:40Z` – `2025-03-31T22:57:30Z`), enforces `test.ts > historical_cutoff_ts`, excludes the `159` previously seen training `(user_id, item_id)` pairs from eligible ground truth without modifying `test_events.parquet`, and collapses repeated unseen test events (`692` eligible pairs) into binary (`0/1`) and graded (`view=1, cart=2, purchase=3`) relevance labels.
  3. **Metrics & Reporting:** Evaluates `popularity_baseline`, `hybrid_candidates`, and `lightgbm_ranked` identically at `K=5, 10` across all users (`n=500`), users with eligible unseen test items (`n=336`), and warm (`469`) / cold-start (`31`) segments, writing reproducible artifacts to `artifacts/evaluation/`.

To avoid unnecessary complexity for a portfolio project while maintaining production realism:
- **SQLite + Parquet** are used instead of a distributed database/data lake — zero external server setup, fast local columnar reads, and relational querying when needed.
- **In-memory artifact loading** inside FastAPI replaces external feature stores like Redis/Feast, keeping deployment self-contained while preserving the exact same logical interface.
- **Clean dependency injection** via `recommender.services` ensures API routes contain zero ML logic and can be unit-tested independently.
