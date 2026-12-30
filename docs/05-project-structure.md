# 05 — Project Structure & Module Responsibilities

> **Status:** Updated after Phase 2. Core configuration, foundational utilities, Python virtual environment, and Vite + React frontend scaffold are now initialized.

## 1. Repository Layout

```text
E-Commerce Product Recommendation Engine/
├── backend/
│   ├── src/
│   │   └── recommender/
│   │       ├── __init__.py
│   │       ├── config/          # Settings, constants, paths, seeds, hyperparams
│   │       ├── data/            # Ingestion, schema validation, cleaning, splits, synthetic generator
│   │       ├── features/        # User, item, user-item features & feature store I/O
│   │       ├── candidates/      # Co-occurrence, TF-IDF, FAISS, popularity, and candidate fusion
│   │       ├── ranking/         # Dataset builder, negative sampling, LightGBM train & inference
│   │       ├── postprocessing/  # Diversity caps (category/brand), filtering, epsilon-greedy
│   │       ├── evaluation/      # Recall@K, Precision@K, MAP@K, NDCG@K, bandit simulation
│   │       ├── services/        # High-level RecommendationService orchestrator & artifact loader
│   │       └── utils/           # Logging, timing, seed control, safe file I/O
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes/              # FastAPI route handlers (/health, /recommend, catalog lookup)
│   │   └── schemas/             # Pydantic request/response contracts
│   ├── scripts/                 # CLI scripts for offline pipeline stages
│   └── tests/                   # Pytest suites mirroring backend packages
│       ├── test_data/
│       ├── test_features/
│       ├── test_candidates/
│       ├── test_ranking/
│       ├── test_postprocessing/
│       ├── test_evaluation/
│       └── test_api/
├── frontend/
│   ├── public/                  # Static assets
│   └── src/
│       ├── components/          # Reusable UI components (ProductCard, ScoreBadge, etc.)
│       ├── pages/               # Home, ProductDetails, RecommendationResults
│       ├── services/            # API client wrapping FastAPI endpoints
│       ├── hooks/               # Custom React hooks for data fetching & state
│       └── styles/              # CSS stylesheets
├── data/
│   ├── raw/                     # Raw input datasets (events.csv, items.csv)
│   ├── processed/               # Cleaned Parquet files & SQLite database
│   └── sample/                  # Small reproducible sample dataset for quick tests
├── artifacts/
│   ├── models/                  # Trained LightGBM models & feature manifests
│   ├── indexes/                 # Co-occurrence maps, TF-IDF vectorizers, FAISS indexes
│   ├── features/                # Precomputed user & item feature tables
│   └── evaluation/              # Offline evaluation & bandit simulation reports
├── docs/                        # Complete technical documentation (docs 01–12)
├── screenshots/                 # UI screenshots & architecture visuals
├── .gitignore
├── .env.example
└── README.md
```

## 2. Backend Module Responsibilities

| Package | Clear Responsibility | Does NOT Do |
| :--- | :--- | :--- |
| `recommender.config` | Load `.env` settings, typed config dataclasses, default weights, and path validation. | Business or ML logic. |
| `recommender.data` | Load `events.csv`/`items.csv`, validate schemas, clean data, assign implicit weights, perform chronological splits, and generate reproducible synthetic datasets. | Feature aggregation or model training. |
| `recommender.features` | Compute user, item, and user-item cross features; read/write feature store artifacts. | Candidate search or ranking. |
| `recommender.candidates` | Implement item-item co-occurrence, TF-IDF content similarity, FAISS nearest-neighbor search, popularity fallback, and weighted candidate fusion. | ML ranking or diversity re-ranking. |
| `recommender.ranking` | Build positive/negative user-grouped ranking datasets, train LightGBM LambdaMART, persist/load model artifacts, and run inference scoring. | HTTP routing or post-processing. |
| `recommender.postprocessing` | Apply category/brand diversity caps, item eligibility filters, and epsilon-greedy exploration. | Model scoring or candidate indexing. |
| `recommender.evaluation` | Compute `Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`, and run epsilon-greedy vs. greedy bandit simulation. | Modify production artifacts. |
| `recommender.services` | Wire loaded artifacts into a single `RecommendationService` for online inference and latency measurement. | HTTP parsing or React rendering. |
| `recommender.utils` | Shared utilities: structured logging, deterministic seeding, timing decorators, safe path checks. | Domain-specific ML logic. |
| `backend.api` | FastAPI app initialization, CORS, exception handlers, `/health` and `/recommend` routes, and Pydantic schemas. | Direct ML computation or file-system training. |

## 3. Backend vs. Frontend Separation

- **Backend (`backend/`):** Self-contained Python package (`src/` layout prevents accidental relative import bugs) plus a thin `api/` web layer. Exposes JSON over HTTP.
- **Frontend (`frontend/`):** Independent React + JavaScript + CSS client communicating solely via `VITE_API_BASE_URL`. Zero shared runtime or Python coupling.
- **Shared Storage (`data/`, `artifacts/`):** Located at the repository root so offline scripts, backend API, and tests reference consistent paths via `recommender.config`.

## 4. Phase 2 Implemented Foundation Files

The following foundational files were added in Phase 2 (no ML algorithms, datasets, API routes, or React application screens yet):
- **Backend Environment:** `backend/.venv/` (gitignored), `backend/requirements.txt` (pinned verified versions), `backend/pytest.ini`.
- **Configuration Module:** `backend/src/recommender/config/constants.py`, `backend/src/recommender/config/settings.py`.
- **Utilities Module:** `backend/src/recommender/utils/paths.py`, `backend/src/recommender/utils/validation.py`, `backend/src/recommender/utils/logging.py`.
- **Unit Tests:** `backend/tests/test_config.py`, `backend/tests/test_utils.py`.
- **Frontend Environment:** `frontend/package.json`, `frontend/vite.config.js`, `frontend/index.html`, `frontend/src/main.jsx`, `frontend/src/App.jsx` (minimal Phase 2 shell), `frontend/src/styles/index.css`.
