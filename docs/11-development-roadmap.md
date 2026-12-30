# 11 — Development Roadmap

> **Status:** Phases 1–19 completed. Project is locally prepared for GitHub publication.

| Phase | Name | Primary Goal |
| :-: | :--- | :--- |
| **1** | Project Foundation | Architecture, directory skeleton, config templates, documentation *(Completed)* |
| **2** | Environment & Core Config | Isolated Python venv, verified FAISS/ML deps, Vite+React scaffold, validated settings & utilities *(Completed)* |
| **3** | Data Layer & Synthetic Data | Reproducible synthetic `users`/`items`/`events`, safe loader, validator, summaries, 40 passing tests *(Completed)* |
| **4** | Implicit Feedback & Chronological Prep | Weighted implicit feedback, user-product aggregation, chronological 70/15/15 split, leakage checks, Parquet outputs, 52 passing tests *(Completed)* |
| **5** | User & Product Feature Engineering | Training-only user, item & interaction feature tables, cold-start preservation, feature validator, 63 passing tests *(Completed)* |
| **6** | Item-Item Co-Occurrence Candidates | Sparse training-only co-occurrence (`item_cooccurrence.parquet`), weighted candidate generator, 73 passing tests *(Completed)* |
| **7** | Content-Based TF-IDF Similarity | Sparse TF-IDF `(200, 177)`, `4,000` content neighbors across all `200` items, content candidate generator, 82 passing tests *(Completed)* |
| **8** | FAISS Vector Indexing & Retrieval | `TruncatedSVD` `(200, 64)` + L2 norm + `faiss.IndexFlatIP`, reload checks, `94.0%` TF-IDF overlap, 92 passing tests *(Completed)* |
| **9** | Popularity-Based Fallback | Training-only global & category popularity (`product_popularity.parquet`), warm/cold/unknown fallback, 99 passing tests *(Completed)* |
| **10** | Hybrid Candidate Generation & Fusion | Rank-based (`1/rank`) weighted fusion across all 4 sources (`0.30/0.30/0.20/0.20`), `hybrid_candidates.parquet`, 108 passing tests *(Completed)* |
| **11** | Ranking Features & Leakage-Safe Datasets | 28 numerical features, graded labels (0–3), `ranking_train`/`ranking_validation` Parquet + manifest, 117 passing tests *(Completed)* |
| **12** | LightGBM LambdaMART Ranking | `LGBMRanker(objective="lambdarank")`, separate `predictor.py`, feature importance report, 123 passing tests *(Completed)* |
| **13** | Recommendation Post-Processing | Seen filtering, dedup, category diversity, top-N, separated-score popularity fallback, 132 passing tests *(Completed)* |
| **14** | Recommendation Service Integration | Unified in-memory `RecommendationService` connecting Phases 10–13, warm/cold/unknown flows, 138 passing tests *(Completed)* |
| **15** | FastAPI Backend Development | REST API (`/health`, `/recommend/{user_id}`, `/items`, `/users`), Pydantic schemas, lifespan, 146 passing tests *(Completed)* |
| **16** | React E-Commerce Frontend | 7-page responsive Vite + React app connected to FastAPI, Vitest (6/6), prod build, 146 backend tests *(Completed)* |
| **17** | End-to-End Integration & Testing | Live FastAPI+Vite E2E verification, CORS, score semantics, 146 backend + 10 frontend tests, 0 prod npm vulns *(Completed)* |
| **18** | Offline Recommendation Evaluation | Leakage-safe unseen-item test evaluation (`692` eligible pairs, `P/R/MAP/NDCG@5,10`), 3-strategy & warm/cold comparisons, 155 backend tests *(Completed)* |
| **19** | Final Docs, QA & GitHub Prep | Portfolio README, doc alignment, security & dependency audit, full regression, artifact integrity, GitHub readiness *(Completed)* |

---

## Detailed Phase Breakdown

### Phase 1: Project Foundation *(Current)*
- **Objective:** Finalize architecture, directory structure, root config files, and full planning documentation.
- **Modules Involved:** Repository root, `docs/`, empty package markers (`__init__.py`).
- **Expected Files:** `.gitignore`, `.env.example`, `README.md`, `docs/01`–`12`, package `__init__.py` files.
- **Testing Requirements:** Directory structure verification, naming consistency audit, documentation completeness review.
- **Completion Criteria:** Approved architecture and documentation before writing any implementation code.

### Phase 2: Environment, Configuration & Utilities *(Completed)*
- **Objective:** Set up reproducible Python and frontend environments, environment-driven configuration, structured logging, centralized path management, and reusable validation helpers.
- **Modules Involved:** `recommender.config`, `recommender.utils`, `backend/tests/`, `frontend/`.
- **Implemented Files:** `backend/requirements.txt`, `backend/pytest.ini`, `config/constants.py`, `config/settings.py`, `utils/paths.py`, `utils/validation.py`, `utils/logging.py`, `tests/test_config.py`, `tests/test_utils.py`, and minimal Vite + React frontend scaffold (`frontend/package.json`, `vite.config.js`, `index.html`, `src/main.jsx`, `src/App.jsx`, `src/styles/index.css`).
- **Testing & Verification:** 27 Pytest unit tests passing; all 12 core Python dependencies including `faiss-cpu==1.16.1` verified on Windows Python 3.10.8; Vite dev server verified.
- **Completion Criteria:** Met. Ready for Phase 3 upon approval.

### Phase 3: Data Layer & Reproducible Synthetic Data
- **Objective:** Implement dataset ingestion, strict schema/data validation, cleaning, implicit feedback weighting, chronological splitting, and a deterministic synthetic dataset generator.
- **Modules Involved:** `recommender.data`, `backend/scripts/`.
- **Expected Files:** `data/schemas.py`, `data/synthetic.py`, `data/loader.py`, `data/validator.py`, `data/splitter.py`, `scripts/prepare_data.py`.
- **Testing Requirements:** Pytest suite in `tests/test_data/` verifying schema rejection, referential integrity, duplicate removal, implicit weights (`1, 3, 5`), and strict chronological ordering (`max(train.ts) <= min(val.ts) <= min(test.ts)`).
- **Completion Criteria:** Reproducible `data/sample/` and `data/processed/` outputs generated and validated.

### Phase 4: Feature Engineering & Feature Store
- **Objective:** Build leakage-free user, item, and user-item feature computation and persistence.
- **Modules Involved:** `recommender.features`, `backend/scripts/`.
- **Expected Files:** `features/user_features.py`, `features/item_features.py`, `features/user_item_features.py`, `features/store.py`, `scripts/build_features.py`.
- **Testing Requirements:** Pytest suite in `tests/test_features/` checking cold-start defaults, price buckets, smoothed conversion rates, and zero future leakage.
- **Completion Criteria:** Feature Parquet tables and `feature_manifest.json` saved in `artifacts/features/`.

### Phase 5: Candidate Generation & Candidate Fusion
- **Objective:** Implement all four candidate generators and weighted deduplicating candidate fusion.
- **Modules Involved:** `recommender.candidates`, `backend/scripts/`.
- **Expected Files:** `candidates/cooccurrence.py`, `candidates/tfidf.py`, `candidates/faiss_index.py`, `candidates/popularity.py`, `candidates/fusion.py`, `scripts/build_indexes.py`.
- **Testing Requirements:** Pytest suite in `tests/test_candidates/` verifying co-occurrence symmetry/normalization, TF-IDF cosine bounds, FAISS top-K recall vs. brute force, cold-start popularity fallback, and deduplicated weighted fusion.
- **Completion Criteria:** Indexes serialized to `artifacts/indexes/` and unit-tested.

### Phase 6: LightGBM LambdaMART Ranking
- **Objective:** Construct user-grouped positive/negative ranking datasets, train LightGBM LambdaMART optimizing NDCG@5 and NDCG@10, and separate inference from training.
- **Modules Involved:** `recommender.ranking`, `backend/scripts/`.
- **Expected Files:** `ranking/dataset_builder.py`, `ranking/trainer.py`, `ranking/predictor.py`, `scripts/train_ranker.py`.
- **Testing Requirements:** Pytest suite in `tests/test_ranking/` verifying group sum integrity, positive label mapping (`cart`/`purchase`), negative sampling determinism, feature schema enforcement, and finite prediction scores.
- **Completion Criteria:** Trained model and manifest persisted in `artifacts/models/` with passing inference tests.

### Phase 7: Post-Processing & Recommendation Service
- **Objective:** Implement diversity caps, product filtering, epsilon-greedy exploration, and the unified `RecommendationService`.
- **Modules Involved:** `recommender.postprocessing`, `recommender.services`.
- **Expected Files:** `postprocessing/diversity.py`, `postprocessing/filters.py`, `postprocessing/exploration.py`, `services/recommendation_service.py`.
- **Testing Requirements:** Pytest suite in `tests/test_postprocessing/` checking strict category/brand cap enforcement, overflow handling, filter correctness, and seeded epsilon-greedy behavior.
- **Completion Criteria:** End-to-end Python service returns ranked, diversified recommendations for warm and cold-start users.

### Phase 8: Offline Evaluation & Bandit Simulation
- **Objective:** Implement `Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`, baseline comparisons, and epsilon-greedy vs. greedy-only bandit simulation.
- **Modules Involved:** `recommender.evaluation`, `backend/scripts/`.
- **Expected Files:** `evaluation/metrics.py`, `evaluation/evaluator.py`, `evaluation/bandit_simulation.py`, `scripts/run_evaluation.py`.
- **Testing Requirements:** Pytest suite in `tests/test_evaluation/` checking exact metric values against hand-calculated edge cases (empty relevant set, perfect ranking, worst ranking) and simulation reproducibility.
- **Completion Criteria:** Verified evaluation reports saved to `artifacts/evaluation/`.

### Phase 9: FastAPI Recommendation Service
- **Objective:** Expose the recommendation engine over HTTP with `GET /health`, `GET /recommend`, and supporting product catalog endpoints for the UI.
- **Modules Involved:** `backend.api`.
- **Expected Files:** `api/main.py`, `api/routes/health.py`, `api/routes/recommend.py`, `api/routes/items.py`, `api/schemas/recommendation.py`.
- **Testing Requirements:** Pytest suite in `tests/test_api/` using FastAPI `TestClient` covering valid requests, cold-start users, `recent_item` queries, invalid parameter errors (`422`), and response latency fields.
- **Completion Criteria:** API serves validated responses cleanly and passes all integration tests.

### Phase 10: React Frontend & Final Integration
- **Objective:** Build the React UI (Home, Product Details with similar items, Recommendation Results) connected to FastAPI, with loading/error states and frontend tests.
- **Modules Involved:** `frontend/`.
- **Expected Files:** `frontend/package.json`, `src/App.jsx`, `src/main.jsx`, `src/services/api.js`, pages, components, hooks, styles, and frontend tests.
- **Testing Requirements:** Frontend component/API-mock tests plus manual end-to-end verification across warm-start, cold-start, and error states.
- **Completion Criteria:** Full-stack application runs cleanly end-to-end with screenshots and updated documentation.
