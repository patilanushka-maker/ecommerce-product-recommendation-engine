# Execution and Validation Log

Chronological record of verified implementation phases, outputs, and test results.

---

### [Phase 1] Project Foundation — Completed
- **Implemented:** Approved multi-stage hybrid architecture, repository directory structure (`43` directories, `21` `__init__.py` markers, `15` `.gitkeep` markers), `.gitignore`, `.env.example`, root `README.md`, and planning documentation (`docs/01`–`12`).
- **Validation:** Directory tree and naming consistency audit passed; zero premature implementation files.

### [Phase 2] Environment, Configuration & Utilities — Completed
- **Implemented:** Isolated Python 3.10.8 venv (`backend/.venv`), pinned `backend/requirements.txt` (including `faiss-cpu==1.16.1`, `lightgbm==4.7.0`, `scikit-learn==1.6.1`, `fastapi==0.115.14`), Vite + React frontend scaffold (`react@19.3.1`, `vite@6.4.6`), `config/constants.py`, `config/settings.py`, `utils/paths.py`, `utils/validation.py`, `utils/logging.py`, and unit tests (`test_config.py`, `test_utils.py`).
- **Validation:** All 12 Python packages imported cleanly; FAISS `IndexFlatIP` smoke test returned `FAISS_TOP1: 0 1.0`; `pytest` passed (`27 passed in 0.36s`); Vite dev server returned `HTTP 200`.

### [Phase 3] Data Layer & Reproducible Synthetic Dataset — Completed
- **Implemented:**
  - `backend/src/recommender/data/generator.py` (reproducible NumPy `default_rng` synthetic dataset generator)
  - `backend/src/recommender/data/loader.py` (checked CSV loaders)
  - `backend/src/recommender/data/validator.py` (strict non-destructive validation rules)
  - `backend/src/recommender/data/summary.py` (readable dataset summary utilities)
  - `backend/scripts/generate_data.py` (CLI generation, validation & summary script)
  - `backend/tests/test_data/` (`test_generator.py`, `test_loader.py`, `test_validator.py`, `test_summary.py`)
  - Generated `data/raw/{users,items,events}.csv` and `data/sample/{users,items,events}.csv`
- **Validation Results (Actual Observed Outputs):**
  - **Raw Dataset (`seed=42`):** `500` users (`472` active in events), `200` products (`190` active in events; `40` per category across 5 categories), `8,000` events (`view`: `5,696`, `cart`: `1,592`, `purchase`: `712`), date range `2025-01-01T00:16:10Z` -> `2025-03-31T22:57:30Z`.
  - **Sample Dataset (`seed=42`):** `30` users (`27` active), `25` products (`23` active; `5` per category), `250` events (`view`: `171`, `cart`: `54`, `purchase`: `25`), date range `2025-01-01T03:35:14Z` -> `2025-03-31T17:46:31Z`.
  - **Reproducibility:** SHA-256 hashes of all three generated CSV files matched identically across two runs (`IDENTICAL_ACROSS_RUNS: True`).
  - **Full Backend Test Suite:** `40 passed in 2.02s` (all 27 Phase 2 tests + 13 Phase 3 data tests).

### [Phase 4] Implicit Feedback & Chronological Data Preparation — Completed
- **Implemented:**
  - `backend/src/recommender/features/implicit_feedback.py` (`view=1`, `cart=3`, `purchase=5`, user-product interaction aggregation)
  - `backend/src/recommender/data/splitter.py` (deterministic chronological 70/15/15 split keeping identical timestamps together + `verify_no_data_leakage`)
  - `backend/src/recommender/features/interaction_stats.py` (per-user, per-product, event distribution, and average interaction strength statistics)
  - `backend/scripts/prepare_data.py` (CLI script saving 4 Parquet files under `data/processed/`)
  - Unit tests: `test_implicit_feedback.py`, `test_interaction_stats.py`, `test_splitter.py`
- **Validation Results (Actual Observed Outputs):**
  - **Train Split:** `5,600` events (`2025-01-01T00:16:10Z` -> `2025-03-04T10:31:57Z`)
  - **Validation Split:** `1,200` events (`2025-03-04T10:51:29Z` -> `2025-03-18T01:22:37Z`)
  - **Test Split:** `1,200` events (`2025-03-18T01:22:40Z` -> `2025-03-31T22:57:30Z`)
  - **Training Stats (Train Only):** `3,656` user-item pairs, `469` unique users, `190` unique products, avg interactions/user `11.9403`, avg unique products/user `7.7953`, avg interactions/product `29.4737`, avg unique users/product `19.2421`, event distribution `{'cart': 1122, 'purchase': 501, 'view': 3977}`, average interaction strength `2.6937`.
  - **Raw `events.csv` Unchanged:** Verified via SHA-256 (`RAW_EVENTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `52 passed in 0.98s` (27 Phase 2 + 13 Phase 3 + 12 Phase 4).

### [Phase 5] User, Product & Interaction Feature Engineering — Completed
- **Implemented:**
  - `backend/src/recommender/features/user_features.py`
  - `backend/src/recommender/features/item_features.py`
  - `backend/src/recommender/features/interaction_features.py`
  - `backend/src/recommender/features/feature_validator.py`
  - `backend/scripts/build_features.py`
  - Unit tests: `test_user_features.py`, `test_item_features.py`, `test_interaction_features.py`, `test_feature_validator.py`
- **Validation Results (Actual Observed Outputs):**
  - **User Features (`user_features.parquet`):** `500` records (`31` cold-start users preserved with zeros); avg `account_age_days` = `149.86` (reference cutoff `2025-03-04T10:31:57Z`), avg `total_interactions` = `11.20`, avg `unique_products_interacted` = `7.31`, avg `average_interaction_strength` = `1.5476`.
  - **Product Features (`item_features.parquet`):** `200` records (`10` cold-start products preserved with zeros); avg `price` = `115.27`, avg `total_interactions` = `28.00`, avg `unique_users` = `18.28`, avg `average_interaction_strength` = `1.6484`.
  - **Interaction Features (`interaction_features.parquet`):** `3,656` unique `(user_id, item_id)` pairs; avg `interaction_count` = `1.5317`, avg `interaction_strength` = `2.6937`.
  - **Raw CSVs & Chronological Splits Unchanged:** Verified via SHA-256 (`RAW_AND_SPLITS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `63 passed in 1.15s` (27 Phase 2 + 13 Phase 3 + 12 Phase 4 + 11 Phase 5).

### [Phase 6] Item-Item Co-Occurrence Candidate Generation — Completed
- **Implemented:**
  - `backend/src/recommender/candidates/cooccurrence.py` (sparse unique-per-user co-occurrence counting, cosine-style normalization in `[0, 1]`, no self-similarity, top-N neighbor cap via `heapq.nsmallest`, Parquet save/load)
  - `backend/src/recommender/candidates/candidate_generator.py` (weighted candidate scoring, seen-item exclusion, deduplication, deterministic sorting by `(-score, item_id)`, cold-start handling)
  - `backend/scripts/build_cooccurrence.py` (CLI build & candidate verification script)
  - Added `COOCCURRENCE_MAX_NEIGHBORS=20` and `item_cooccurrence_path` to `config/settings.py` & `.env.example`
  - Unit tests: `test_cooccurrence.py`, `test_candidate_generator.py`
- **Validation Results (Actual Observed Outputs):**
  - **Artifact (`artifacts/features/item_cooccurrence.parquet`):** `3,800` relationships across `190` products with neighbors (max `20` per item; `19,579` bytes).
  - **Similarity Range:** min `0.086066`, max `0.538028` (all strictly within `[0, 1]`, zero self-similarity).
  - **Sample Users Tested (`5` users, top `10`):** `U0001` (`10` candidates), `U0002` (`10`), `U0003` (`10`), `U0004` (`10`), and cold-start `U0081` (`0` candidates); all deterministic with 0 seen-item overlap.
  - **Previous Feature Tables Unchanged:** Verified via SHA-256 (`PREV_FEATURES_UNCHANGED: True`).
  - **Full Backend Test Suite:** `73 passed in 1.47s` (27 Phase 2 + 13 Phase 3 + 12 Phase 4 + 11 Phase 5 + 10 Phase 6).

### [Phase 7] Content-Based Recommendation Using TF-IDF — Completed
- **Implemented:**
  - `backend/src/recommender/candidates/text_preprocessing.py` (lowercase, whitespace normalization, null-safe field combination)
  - `backend/src/recommender/candidates/content_similarity.py` (sparse `TfidfVectorizer(norm="l2")`, row-by-row sparse cosine similarity, self-exclusion, deterministic top-N neighbors, 4-artifact save/load)
  - `backend/src/recommender/candidates/content_candidate_generator.py` (weighted user content candidate scoring, seen-item exclusion, deduplication, deterministic sorting)
  - `backend/scripts/build_content_similarity.py` (CLI build, reload verification & sample user test script)
  - Unit tests: `test_text_preprocessing.py`, `test_content_similarity.py`, `test_content_candidate_generator.py`
- **Validation Results (Actual Observed Outputs):**
  - **Catalog Processed:** `200` products -> TF-IDF matrix shape `(200, 177)`, `177` vocabulary terms.
  - **Coverage & Cold-Start:** `200 / 200` products received content neighbors (`4,000` total top-20 similarity relations, including all 10 cold-start products).
  - **Similarity Range:** min `0.163917`, max `1.000000` (zero self-similarity; all within `[0, 1]`).
  - **Artifacts (`artifacts/features/`):** `tfidf_matrix.npz` (`15,447` B), `tfidf_vectorizer.joblib` (`7,407` B), `item_content_similarity.parquet` (`31,810` B), `content_item_mapping.json` (`6,542` B) — reload round-trip verified exact.
  - **Sample Users Tested (`5` users, top `10`):** `U0001` (`10`), `U0002` (`10`), `U0003` (`10`), `U0004` (`10`), cold-start `U0081` (`0`); all deterministic with 0 seen-item overlap.
  - **Full Backend Test Suite:** `82 passed in 2.28s` (27 Phase 2 + 13 Phase 3 + 12 Phase 4 + 11 Phase 5 + 10 Phase 6 + 9 Phase 7).

### [Phase 8] FAISS Vector Indexing & Similarity Retrieval — Completed
- **Implemented:**
  - `backend/src/recommender/candidates/vector_projection.py` (`TruncatedSVD` + zero-safe L2 normalization to `float32`)
  - `backend/src/recommender/candidates/faiss_index.py` (`IndexFlatIP` construction, exact inner-product search, self-exclusion, deterministic sorting, 4-artifact persistence)
  - `backend/src/recommender/candidates/faiss_candidate_retrieval.py` (product-to-product similarity DataFrame retrieval)
  - `backend/scripts/build_faiss_index.py` (build, reload verification, and sparse TF-IDF overlap comparison)
  - Added `FAISS_VECTOR_DIM=64` to `config/settings.py` & `.env.example`
  - Unit tests: `test_vector_projection.py`, `test_faiss_index.py`, `test_faiss_candidate_retrieval.py`
- **Validation Results (Actual Observed Outputs):**
  - **TF-IDF -> Projected Dimensions:** `(200, 177)` -> `(200, 64)` (`float32`), SVD explained variance sum `0.9381`, `0` zero vectors, non-zero L2 norms `min=1.000000, max=1.000000`.
  - **FAISS Index:** `IndexFlatIP`, `ntotal = 200` indexed products.
  - **Artifacts (`artifacts/indexes/`):** `product_vectors.npy` (`51,328` B), `product_faiss.index` (`51,245` B), `faiss_item_mapping.json` (`6,542` B), `vector_projection_metadata.json` (`453` B) — reload match `True` across all queries.
  - **Sparse TF-IDF Top-10 Overlap (`5` sample items):** `I0001` (`10/10`), `I0002` (`10/10`), `I0003` (`9/10`), `I0004` (`9/10`), cold-start `I0200` (`9/10`) -> **`94.0%` average overlap**.
  - **Previous Phase 1–7 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `92 passed in 2.44s` (82 previous + 10 Phase 8 tests).

### [Phase 9] Popularity-Based Recommendation Fallback — Completed
- **Implemented:**
  - `backend/src/recommender/candidates/popularity.py` (training-only weighted popularity, global & category ranks, deterministic tie-breaking, zero-interaction preservation, Parquet persistence)
  - `backend/src/recommender/candidates/popularity_candidate_generator.py` (warm-user category-first fallback with global backfill, cold-start/unknown global fallback, seen-item exclusion)
  - `backend/scripts/build_popularity.py` (build, reload verification, and warm/cold/unknown sample checks)
  - Unit tests: `test_popularity.py`, `test_popularity_candidate_generator.py`
- **Validation Results (Actual Observed Outputs):**
  - **Artifact (`artifacts/features/product_popularity.parquet`):** `200` catalogue products (`10` zero-interaction items preserved with `popularity_score=0.0`; `10,295` bytes), reload round-trip exact.
  - **Global Top 3:** `#1 I0022` (Fashion, `102.0`), `#2 I0127` (Fashion, `99.0`), `#3 I0142` (Fashion, `97.0`).
  - **Category Leaders:** Books `I0054 (82.0)`, Electronics `I0061 (76.0)`, Fashion `I0022 (102.0)`, Home & Kitchen `I0063 (89.0)`, Sports `I0150 (83.0)`.
  - **Sample Fallback Checks (Top 10):** Warm `U0001` (`10` `category_popularity`, seen excluded), Cold-start `U0081` (`10` `global_popularity`), Unknown `U9999` (`10` `global_popularity`); all deterministic.
  - **Previous Phase 1–8 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `99 passed in 2.91s` (92 previous + 7 Phase 9 tests).

### [Phase 10] Hybrid Candidate Generation & Fusion — Completed
- **Implemented:**
  - `backend/src/recommender/candidates/candidate_fusion.py` (rank-based `1/rank` normalization, weighted fusion, deduplication, source tracking, deterministic tie-breaking)
  - `backend/src/recommender/candidates/hybrid_candidate_generator.py` (orchestrates co-occurrence, TF-IDF, FAISS user-history adapter, and popularity fallback)
  - `backend/scripts/build_hybrid_candidates.py` (sample hybrid generation for 6 representative users + reload check)
  - Updated `config/settings.py` & `.env.example` with `COOCCURRENCE_WEIGHT=0.30`, `CONTENT_WEIGHT=0.30`, `FAISS_WEIGHT=0.20`, `POPULARITY_WEIGHT=0.20` (backwards-compatible)
  - Unit tests: `test_candidate_fusion.py`, `test_hybrid_candidate_generator.py`
- **Validation Results (Actual Observed Outputs):**
  - **Sample Scope:** 6 representative users (4 warm `U0001`–`U0004`, 1 cold-start `U0081`, 1 unknown `U9999`), top `20` fused candidates each -> `120` rows (`78` unique items).
  - **Raw Per-Source Candidates:** `cooccurrence: 110`, `content: 110`, `faiss: 110`, `popularity: 180`.
  - **Final Fused Source Contributions:** `content: 67`, `cooccurrence: 66`, `faiss: 69`, `popularity: 117`.
  - **Artifact (`artifacts/features/hybrid_candidates.parquet`):** `7,849` bytes, reload round-trip exact; seen-item exclusion and determinism verified across all 6 users.
  - **Previous Phase 1–9 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `108 passed in 2.68s` (99 previous + 9 Phase 10 tests).

### [Phase 11] Ranking Feature Engineering & Leakage-Safe Dataset Preparation — Completed
- **Implemented:**
  - `backend/src/recommender/ranking/labels.py` (graded relevance labels 0/1/2/3 from strongest future event)
  - `backend/src/recommender/ranking/ranking_features.py` (28 numerical LightGBM-ready historical, candidate-source, and category-preference features)
  - `backend/src/recommender/ranking/feature_validator.py` (strict schema, dtype, NaN/Inf, duplicate-pair, label-range, and seen-item checks)
  - `backend/src/recommender/ranking/dataset_builder.py` (two-way chronological split + leakage-safe historical-only ranking dataset builder)
  - `backend/scripts/build_ranking_dataset.py` (builds and verifies `ranking_train.parquet`, `ranking_validation.parquet`, and `ranking_feature_manifest.json`)
  - Unit tests: `test_labels.py`, `test_ranking_features.py`, `test_feature_validator.py`, `test_dataset_builder.py`
- **Validation Results (Actual Observed Outputs):**
  - **`ranking_train.parquet` (`145,358` B):** `7,600` rows (`380` users, `200` items), history `2025-01-01T00:16:10Z` -> `2025-02-17T13:42:07Z`, labels `2025-02-17T13:47:23Z` -> `2025-03-04T10:31:57Z`, label dist `{0: 7258, 1: 241, 2: 53, 3: 48}`, `NaNs=0`, `Infs=0`, `DupPairs=0`.
  - **`ranking_validation.parquet` (`140,177` B):** `6,960` rows (`348` users, `199` items), history `2025-01-01T00:16:10Z` -> `2025-03-04T10:31:57Z`, labels `2025-03-04T10:51:29Z` -> `2025-03-18T01:22:37Z`, label dist `{0: 6653, 1: 218, 2: 54, 3: 35}`, `NaNs=0`, `Infs=0`, `DupPairs=0`.
  - **Manifest (`ranking_feature_manifest.json`, `3,052` B) & Reload:** Exact round-trip match; `test_events.parquet` untouched.
  - **Previous Phase 1–10 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `117 passed in 2.83s` (108 previous + 9 Phase 11 tests).

### [Phase 12] LightGBM LambdaMART Ranking Model Training — Completed
- **Implemented:**
  - `backend/src/recommender/ranking/trainer.py` (`LGBMRanker(objective="lambdarank")`, `user_id` query grouping, early stopping, feature importance extraction, artifact persistence)
  - `backend/src/recommender/ranking/predictor.py` (stateless booster loading, schema validation, finite aligned predictions, descending sort)
  - `backend/scripts/train_ranker.py` (trains strictly on `ranking_train.parquet` + `ranking_validation.parquet`, verifies reload & reproducibility; never touches `test_events.parquet`)
  - Unit tests: `test_trainer.py`, `test_predictor.py`
- **Validation Results (Actual Observed Outputs):**
  - **Training (`7,600` rows, `380` groups):** best iteration `2 / 200`, `ndcg@5 = 0.599534`, `ndcg@10 = 0.658203`.
  - **Validation (`6,960` rows, `348` groups):** `ndcg@5 = 0.521294`, `ndcg@10 = 0.569316`.
  - **Saved Artifacts (`artifacts/models/`):** `lambdamart_model.txt` (`7,333` B), `lambdamart_metadata.json` (`3,340` B), `feature_manifest.json` (`2,067` B), `feature_importance.json` (`4,347` B).
  - **Reload & Reproducibility:** `finite=True | reload_match=True | reproducible=True | sorted=True`.
  - **Previous Phase 1–11 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `123 passed in 3.26s` (117 previous + 6 Phase 12 tests).

### [Phase 13] Recommendation Post-Processing — Completed
- **Implemented:**
  - `backend/src/recommender/postprocessing/recommendation_postprocessor.py` (`postprocess_recommendations`, `PostprocessingConfig`, `POSTPROCESSED_COLUMNS`)
  - `backend/src/recommender/postprocessing/__init__.py`
  - Unit tests: `backend/tests/test_postprocessing/test_recommendation_postprocessor.py` (8 comprehensive test functions covering all 20 required scenarios)
- **Validation Results (Actual Observed Outputs):**
  - **Warm User Integration (`U0001`, `top_n=10`, `max_per_category=3`):** Returned `10` unseen items across `{'Books': 3, 'Sports': 3, 'Electronics': 3, 'Fashion': 1}`, preserving top-3 LightGBM-ranked `Books` items (`I0129`, `I0104`, `I0019`) and backfilling via `category_popularity` and `global_popularity`.
  - **Cold-Start User Integration (`U0081`, `top_n=5`, `max_per_category=2`):** Returned `5` diverse items (`I0022`, `I0127`, `I0063`, `I0150`, `I0054`) via `global_popularity` with `Fashion` capped at `2`.
  - **Previous Phase 1–12 Artifacts Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `131 passed in 7.61s` (123 previous + 8 Phase 13 test functions).
  - **Targeted Score-Semantics Correction:** Separated LightGBM `ranking_score` (`score_type="lightgbm"`, `fallback_score=NaN`) from popularity fallback `fallback_score` (`score_type="popularity"`, `ranking_score=NaN`) and added dedicated unit test coverage (`132 passed`).

### [Phase 14] Recommendation Service Integration — Completed
- **Implemented:**
  - `backend/src/recommender/services/recommendation_service.py` (`RecommendationService`, `RecommendationResponse`)
  - `backend/src/recommender/services/__init__.py`
  - Unit & integration tests: `backend/tests/test_services/test_recommendation_service.py`
- **Validation Results (Actual Observed Outputs):**
  - **Warm User (`U0001`, `top_n=5`, `max_per_category=3`):** `20` hybrid candidates -> `5` final recommendations (`I0129`, `I0104`, `I0019` via `lightgbm`; `I0150`, `I0120` via `popularity` fallback with `ranking_score=NaN`, `fallback_score=83.0/77.0`), latency `123.12 ms`.
  - **Cold-Start (`U0081`) & Unknown (`U9999`):** Both `is_cold_start=True`, `20` popularity candidates -> `5` final diverse recommendations (`I0061`, `I0107`, `I0120`, `I0022`, `I0024`), latencies `92.94 ms` / `102.39 ms`.
  - **Previous Phase 1–12 Artifacts & Model Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`); zero access to `test_events.parquet`, `ranking_train.parquet`, or `ranking_validation.parquet`.
  - **Full Backend Test Suite:** `138 passed in 4.42s` (132 previous + 6 Phase 14 service tests).

### [Phase 15] FastAPI Backend Development — Completed
- **Implemented:**
  - `backend/api/main.py` (lifespan initialization, restricted local CORS, safe 500 handler)
  - `backend/api/dependencies.py` (service & user catalogue dependency providers with 503 guards)
  - `backend/api/schemas/` (`common.py`, `product.py`, `user.py`, `recommendation.py`)
  - `backend/api/routes/` (`health.py`, `recommendations.py`, `items.py`, `users.py`)
  - Unit & integration tests: `backend/tests/test_api/test_api_endpoints.py`
- **Validation Results (Actual Observed Outputs):**
  - **Live Uvicorn Smoke Test (`127.0.0.1:8000`):** All 7 endpoints (`GET /health`, `GET /items`, `GET /items/I0001`, `GET /users`, `GET /recommend/U0001`, `GET /recommend/U0081`, `GET /recommend/U9999`) returned `HTTP 200` with strict valid JSON (`NaN` converted to `null`).
  - **Observed Latencies:** `U0001` (`83.66 ms`), `U0081` (`75.39 ms`), `U9999` (`77.98 ms`).
  - **Previous Phase 1–12 Artifacts & Model Unchanged:** Verified via SHA-256 (`PREV_ARTIFACTS_UNCHANGED: True`).
  - **Full Backend Test Suite:** `146 passed in 5.89s` (138 previous + 8 Phase 15 API tests).

### [Phase 16] React E-Commerce Frontend Development — Completed
- **Implemented:**
  - Services: `api.js`, `productService.js`, `recommendationService.js`, `userService.js`
  - Shared UI components: `Navbar.jsx`, `Footer.jsx`, `ProductCard.jsx`, `RecommendationCard.jsx`, `LoadingSpinner.jsx`, `ErrorMessage.jsx`, `EmptyState.jsx`
  - Pages: `Home.jsx`, `Products.jsx`, `ProductDetails.jsx`, `Recommendations.jsx`, `Users.jsx`, `AboutProject.jsx`, `NotFound.jsx`
  - Stylesheets: `styles/index.css`, `styles/components.css`, `styles/pages.css`
  - Frontend tests: `frontend/src/test/App.test.jsx` (Vitest + React Testing Library)
- **Validation Results (Actual Observed Outputs):**
  - **Frontend Vitest Suite (`npm run test --prefix frontend`):** `6 passed (6)` in `255ms`.
  - **Vite Production Build (`npm run build --prefix frontend`):** `61 modules transformed`, built cleanly in `919ms`.
  - **Backend Pytest Suite:** `146 passed in 7.97s` (zero regressions).

### Phase 17 — End-to-End Integration & Testing (Completed)
- **Live Server Startup & CORS Verification:**
  - FastAPI (`http://127.0.0.1:8000`) initialized `RecommendationService` once on startup (`service_ready: true`); Vite (`http://127.0.0.1:5173`) served the React SPA (`HTTP 200`, `<div id="root">` verified).
  - Verified `Access-Control-Allow-Origin: http://127.0.0.1:5173` on `/health`.
- **Live End-to-End API & Score Semantics Verification:**
  - `GET /items?skip=0&limit=12` and `skip=12&limit=12`: `200 OK`, 12 disjoint items per page, `total=200`.
  - `GET /items/I0001`: `200 OK`; `GET /items/I9999`: `404 Not Found` (`{"detail":"Product 'I9999' not found."}`).
  - `GET /users?skip=0&limit=50`: `200 OK`, 50 returned, `total=500`.
  - `GET /recommend/U0001?top_n=10&max_per_category=3`: `200 OK`, `is_cold_start=False`, `candidate_count=20`, `recommendation_count=10`, `latency_ms=144.947`, `score_types={'lightgbm', 'popularity'}`, strict score separation verified, zero `NaN`/`Infinity` in JSON.
  - `GET /recommend/U0001?top_n=4&max_per_category=2`: `200 OK`, `recommendation_count=4`, `max_cat_count=2` (`{'Books': 2, 'Sports': 2}`).
  - `GET /recommend/U0081` & `GET /recommend/U9999`: `200 OK`, `is_cold_start=True`, `recommendation_count=10`, valid scores.
  - `GET /recommend/U0001?top_n=0` & `max_per_category=-1`: `422 Unprocessable Entity`, zero stack traces or internal paths.
- **Browser Visual Verification Note:**
  - Automated Chrome DevTools verification could not connect (`ENOENT: DevToolsActivePort`, remote debugging not enabled in host Chrome). Responsive breakpoints (`@media (max-width: 768px)` mobile navbar toggle and `@media (max-width: 820px)` hero grid collapse) and fluid CSS grids were inspected statically; interactive browser rendering should be visually spot-checked locally or with Chrome remote debugging enabled.
- **Added Frontend Integration Tests (`frontend/src/test/App.test.jsx`):**
  - Added 4 tests covering `top_n`/`max_per_category` query-parameter submission, null-score `"Not available"` rendering (never `0`), malformed JSON response error handling, and `Products` pagination (`skip=12`).
- **Validation & Security:**
  - **Backend Pytest Suite:** `146 passed in 7.05s`.
  - **Frontend Vitest Suite:** `10 passed in 4.05s`.
  - **Frontend Production Build (`vite build`):** Passed in `954ms`.
  - **Dependency Audit (`npm audit --prefix frontend --omit=dev`):** `0` production vulnerabilities (5 transitive dev-only notices confined to Vitest/jsdom).
  - **Artifact Integrity:** Confirmed Phase 1–12 artifacts (`test_events.parquet`, `lambdamart_model.txt`, `lambdamart_metadata.json`, `ranking_train.parquet`, `ranking_validation.parquet`, `product_popularity.parquet`, `product_faiss.index`) remain untouched via SHA-256 hashes.

### Phase 18 — Offline Recommendation Evaluation (Completed)
- **Verified Chronological Boundaries & Test Statistics:**
  - Historical training snapshot (`data/processed/train_events.parquet`): `5,600` events (`2025-01-01T00:16:10Z` to `2025-03-04T10:31:57Z`).
  - Untouched test period (`data/processed/test_events.parquet`): `1,200` events (`2025-03-18T01:22:40Z` to `2025-03-31T22:57:30Z`), event breakdown `view=867`, `cart=229`, `purchase=104`, `851` unique `(user_id, item_id)` pairs (`238` repeated pairs collapsed via strongest event), `355` distinct test users (`353` warm, `2` cold-start), `189` distinct test items (`100%` in catalogue).
  - Evaluated users: `500` total (`469` warm, `31` cold-start; `355` with >= 1 relevant test item, `145` without).
- **Measured Offline Results (`K=5, 10`, zero-positive users scored `0.0`):**
  - `popularity_baseline`:
    - All users (`n=500`): `P@5=0.0212`, `R@5=0.0453`, `MAP@5=0.0249`, `NDCG@5=0.0354` | `P@10=0.0126`, `R@10=0.0513`, `MAP@10=0.0255`, `NDCG@10=0.0377`.
    - Positive users (`n=355`): `P@5=0.0299`, `R@5=0.0638`, `MAP@5=0.0350`, `NDCG@5=0.0498` | `P@10=0.0177`, `R@10=0.0722`, `MAP@10=0.0359`, `NDCG@10=0.0532`.
    - Coverage@10: `42/200` (`21.0%`), `avg_cats=4.08`, `avg_cat_diversity=0.4076`.
  - `hybrid_candidates`:
    - All users (`n=500`): `P@5=0.0184`, `R@5=0.0387`, `MAP@5=0.0195`, `NDCG@5=0.0301` | `P@10=0.0104`, `R@10=0.0423`, `MAP@10=0.0198`, `NDCG@10=0.0314`.
    - Positive users (`n=355`): `P@5=0.0259`, `R@5=0.0545`, `MAP@5=0.0275`, `NDCG@5=0.0425` | `P@10=0.0146`, `R@10=0.0596`, `MAP@10=0.0279`, `NDCG@10=0.0443`.
    - Coverage@10: `194/200` (`97.0%`), `avg_cats=4.08`, `avg_cat_diversity=0.4076`.
  - `lightgbm_ranked`:
    - All users (`n=500`): `P@5=0.0164`, `R@5=0.0299`, `MAP@5=0.0165`, `NDCG@5=0.0272` | `P@10=0.0092`, `R@10=0.0347`, `MAP@10=0.0169`, `NDCG@10=0.0287`.
    - Positive users (`n=355`): `P@5=0.0231`, `R@5=0.0421`, `MAP@5=0.0232`, `NDCG@5=0.0384` | `P@10=0.0130`, `R@10=0.0489`, `MAP@10=0.0237`, `NDCG@10=0.0405`.
    - Coverage@10: `175/200` (`87.5%`), `avg_cats=4.14`, `avg_cat_diversity=0.4138`.
  - Cold-start segment (`31` total, only `2` with test positives): `0.0` across all 3 strategies (sample size `n=2` is too small for conclusions).
- **Reproducibility, Leakage Audit & Tests:**
  - Focused evaluation tests (`backend/tests/test_evaluation/`): `7 passed in 2.05s` (including monkeypatch leakage guards on candidate generation, feature engineering, popularity, and training).
  - Full backend Pytest suite: `153 passed in 5.77s`.
  - Determinism: Run 1 (`1m23s`) and Run 2 (`1m23s`) produced bit-for-bit identical `evaluation_metrics.json` and `evaluation_user_results.parquet` (`1,500` rows, `0` duplicates, zero `NaN`/`Infinity`).
  - Artifact integrity: All Phase 1–12 SHA-256 hashes confirmed unchanged.
- **Documented Limitations:** Small synthetic dataset, `159/851` test pairs were already seen in training (excluded by serving filter), LightGBM stopped early at iteration `2`, cold-start users receive tied LightGBM scores when historical features are identical, and offline metrics do not prove production business impact.

### Phase 18 Methodology Audit — Unseen-Item Eligible Ground-Truth Correction (Completed)
- **Audit Finding:** The initial Phase 18 run included all `851` raw test `(user_id, item_id)` pairs in the ground-truth denominator, including `159` pairs already seen in `train_events.parquet`. Because all three serving strategies exclude previously seen training items, the task is **unseen-item recommendation** and leaving those `159` pairs in the denominator artificially depressed Recall@K, MAP@K, and NDCG@K (and included `19` users who only had repeat interactions).
- **Correction Applied:** Added `seen_user_item_pairs` exclusion to `evaluation_labels.py:build_test_relevance_labels()` and passed training-period seen pairs from `evaluation_runner.py:run_offline_evaluation()`. Original `data/processed/test_events.parquet` was NOT modified; model and splits were NOT changed.
  - Raw test pairs: `851` | Excluded seen pairs: `159` | Eligible unseen pairs: `692`.
  - Eligible positive users: `336` (`334` warm, `2` cold-start) | Users without eligible unseen items: `164`.
- **Corrected Unseen-Item Results (`K=5, 10`, replacing the pre-audit all-pairs numbers above):**
  - `popularity_baseline`:
    - All users (`n=500`): `P@5=0.0212`, `R@5=0.0493`, `MAP@5=0.0267`, `NDCG@5=0.0381` | `P@10=0.0126`, `R@10=0.0561`, `MAP@10=0.0276`, `NDCG@10=0.0409`.
    - Eligible positive users (`n=336`): `P@5=0.0315`, `R@5=0.0734`, `MAP@5=0.0397`, `NDCG@5=0.0567` | `P@10=0.0187`, `R@10=0.0835`, `MAP@10=0.0411`, `NDCG@10=0.0608`.
  - `hybrid_candidates`:
    - All users (`n=500`): `P@5=0.0184`, `R@5=0.0430`, `MAP@5=0.0218`, `NDCG@5=0.0336` | `P@10=0.0104`, `R@10=0.0474`, `MAP@10=0.0225`, `NDCG@10=0.0352`.
    - Eligible positive users (`n=336`): `P@5=0.0274`, `R@5=0.0640`, `MAP@5=0.0324`, `NDCG@5=0.0500` | `P@10=0.0155`, `R@10=0.0705`, `MAP@10=0.0335`, `NDCG@10=0.0524`.
  - `lightgbm_ranked`:
    - All users (`n=500`): `P@5=0.0164`, `R@5=0.0352`, `MAP@5=0.0188`, `NDCG@5=0.0299` | `P@10=0.0092`, `R@10=0.0404`, `MAP@10=0.0194`, `NDCG@10=0.0317`.
    - Eligible positive users (`n=336`): `P@5=0.0244`, `R@5=0.0524`, `MAP@5=0.0279`, `NDCG@5=0.0445` | `P@10=0.0137`, `R@10=0.0600`, `MAP@10=0.0289`, `NDCG@10=0.0471`.
- **Verification:** Focused evaluation tests: `9 passed in 5.87s`; full backend Pytest: `155 passed in 15.65s`; Run 1 vs. Run 2 bit-for-bit identical (`TOTAL_ELIGIBLE_PAIRS_SUM=692`); all Phase 1–12 SHA-256 hashes confirmed unchanged.

### Phase 19 — Final Documentation, QA & GitHub Preparation (Completed)
- **Repository & Privacy Audit:** Verified zero hardcoded local Windows paths or secrets across `README.md`, `docs/*.md`, `.env.example`, `backend/src`, `backend/api`, and `frontend/src`. Verified `.gitignore` excludes `.venv/`, `node_modules/`, `__pycache__/`, `.pytest_cache/`, `.env`, `frontend/dist/`, `data/raw/*`, `data/processed/*`, and `artifacts/*` while preserving `.gitkeep` and `data/sample/`.
- **Documentation Alignment:** Rewrote root `README.md` with all 28 portfolio sections (including corrected Phase 18 unseen-item results, manual screenshot guide, verified Windows commands, leakage safeguards, security/privacy, and limitations); aligned status banners across `docs/README.md`, `docs/01-project-overview.md`, `docs/10-evaluation-strategy.md`, and `docs/11-development-roadmap.md`.
- **Final Regression, Build & Live Smoke Verification:**
  - Backend Pytest: `155 passed in 7.60s`.
  - Frontend Vitest: `10 passed in 4.63s`.
  - Frontend Production Build (`vite build`): Passed in `1.70s`.
  - Live FastAPI (`http://127.0.0.1:8000`) + Vite (`http://127.0.0.1:5173`): `200 OK` on `/health`, Vite `/`, `/items`, `/items/I0001`, `/users`, `/recommend/U0001` (`cold=False`, `['lightgbm', 'popularity']`), and `/recommend/U0081` (`cold=True`, `['lightgbm']`).
- **Dependency Audit:** `npm audit --prefix frontend --omit=dev` reported `0` production vulnerabilities; full `npm audit --prefix frontend` reported `5` transitive dev-only notices (`1 moderate`, `2 high`, `2 critical`) confined to the Vitest/jsdom test toolchain.
- **Artifact Integrity:** Confirmed all Phase 1–12 artifacts and corrected Phase 18 evaluation artifacts remain unchanged via SHA-256 hashes.
- **GitHub Readiness:** Locally prepared for GitHub publication. Pending user decisions: choosing a `LICENSE`, capturing real screenshots into `screenshots/`, initializing `.git`, and pushing to a remote repository.
