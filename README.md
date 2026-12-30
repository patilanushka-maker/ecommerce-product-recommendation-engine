# E-Commerce Product Recommendation Engine

A full-stack, end-to-end hybrid e-commerce product recommendation system built with Python, Data Structures and Algorithms (DSA), LightGBM LambdaMART, FAISS, FastAPI, and React.

**Portfolio and Synthetic Data Disclosure:** This is an engineering portfolio project built entirely on a reproducible synthetic e-commerce dataset (500 synthetic users, 200 synthetic catalogue products, and 8,000 synthetic interaction events). It contains no real customer data, makes no production deployment claims, and reports only verified offline metrics.

---

## Executive Summary (For Technical Leaders and Hiring Managers)

Modern e-commerce platforms rely on multi-stage recommendation pipelines to help shoppers discover relevant products quickly without showing duplicate items, previously viewed items, or lists dominated by a single category.

This project implements that full architecture end-to-end:
- **Retrieval Stage (Recall):** Combines four independent candidate sources (item-item co-occurrence, TF-IDF content similarity, FAISS vector search, and popularity fallback) and merges them via reciprocal-rank hybrid fusion.
- **Ranking Stage (Precision):** Scores fused candidates using a LightGBM LambdaMART learning-to-rank model over 28 leakage-safe historical user, product, and interaction features.
- **Post-Processing Stage (Business Rules):** Filters invalid and previously seen products, deduplicates candidates, enforces category diversity caps, and applies popularity backfill with separated score semantics.
- **Serving and UI:** Exposes the recommendation service through a validated FastAPI REST API and a responsive React + Vite web application.
- **Evaluation:** Measures unseen-item ranking quality (`Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K`) and catalogue coverage on an untouched chronological test split, with automated monkeypatch tests enforcing zero test-data leakage.

---

## Application Screenshots

### 1. Homepage and Pipeline Overview
![Homepage and Featured Products](images/01-homepage.jpg)

### 2. Product Catalogue Listing
![Product Catalogue Listing](images/02-products-catalogue.jpg)

### 3. Product Details Page
![Product Details Page](images/03-product-details.jpg)

### 4. Personalized Recommendations Workbench
![Personalized Recommendations Workbench](images/04-recommendations-workbench.jpg)

### 5. Synthetic Users Directory
![Synthetic Users Directory](images/05-synthetic-users.jpg)

### 6. About Project and Architecture Overview
![About Project Page](images/06-about-project.jpg)

---

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Interaction Data<br/>users.csv, items.csv, events.csv] --> B[Data Validation and Chronological Split<br/>70% Train / 15% Validation / 15% Test]
    B --> C[Feature Engineering<br/>Training-Only User, Item and Interaction Tables]
    C --> D[Candidate Generation]
    D --> D1[Item-Item Co-Occurrence]
    D --> D2[TF-IDF Content Similarity]
    D --> D3[FAISS Vector Retrieval]
    D --> D4[Popularity Fallback]
    D1 --> E[Hybrid Candidate Fusion<br/>1/rank Weighted Merge]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F[Ranking Feature Generation<br/>28 Historical Numerical Features]
    F --> G[LightGBM LambdaMART Ranking<br/>Pre-Trained LGBMRanker]
    G --> H[Recommendation Post-Processing<br/>Seen Filter, Dedup, Category Cap, Top-N, Fallback]
    H --> I[FastAPI Backend<br/>/health, /items, /users, /recommend]
    I --> J[React + Vite Frontend<br/>Catalogue, Details, Recommendations, Users]
```

---

## Technology Stack

| Layer | Technologies (Verified Versions) |
| :--- | :--- |
| **Backend and API** | Python 3.10.8, FastAPI 0.115.14, Uvicorn 0.34.3, Pydantic 2.11.7 |
| **Data Processing** | Pandas 2.2.3, NumPy 2.2.6, PyArrow 20.0.0, Parquet, CSV |
| **Machine Learning and Search** | LightGBM 4.7.0, Scikit-learn 1.6.1, faiss-cpu 1.16.1 |
| **Frontend** | React 19, React Router 7, Vite 6.4.6, JavaScript, CSS |
| **Testing** | Pytest 8.4.2 (155 backend tests), HTTPX 0.28.1, Vitest 3.2.7 (11 frontend tests), React Testing Library |

---

## Dataset and Chronological Splitting

All datasets are deterministically generated with fixed seed `42` (`backend/src/recommender/data/generator.py`):
- `data/raw/users.csv` (500 rows): `user_id`, `age_group`, `location`, `registration_date`.
- `data/raw/items.csv` (200 rows): `item_id`, `title`, `category`, `brand`, `price`, `desc_text`, `tags` across 5 categories (`Electronics`, `Fashion`, `Home and Kitchen`, `Books`, `Sports`).
- `data/raw/events.csv` (8,000 rows): `user_id`, `item_id`, `event` (`view`, `cart`, `purchase`), `ts` (UTC timestamps).
- Small sample CSV files are committed under `data/sample/` for quick inspection.

**Implicit Feedback Weights:** `view = 1.0`, `cart = 3.0`, `purchase = 5.0` (the original `event` column is always preserved).

**Strict Chronological Splits (`data/processed/`):**
- `train_events.parquet`: 5,600 events (`2025-01-01T00:16:10Z` to `2025-03-04T10:31:57Z`)
- `validation_events.parquet`: 1,200 events (`2025-03-04T10:51:29Z` to `2025-03-18T01:22:37Z`)
- `test_events.parquet`: 1,200 events (`2025-03-18T01:22:40Z` to `2025-03-31T22:57:30Z`)

---

## Recommendation Pipeline Details

1. **Item-Item Co-Occurrence (`candidates/cooccurrence.py`):** Sparse cosine-normalized co-occurrence computed strictly from training interactions.
2. **TF-IDF Content Similarity (`candidates/content_similarity.py`):** Sparse TF-IDF (`200 x 177`) over product metadata (`title`, `category`, `brand`, `desc_text`, `tags`) with top-neighbour cosine similarity covering all 200 catalogue items, including cold-start items.
3. **FAISS Vector Retrieval (`candidates/vector_projection.py`, `candidates/faiss_index.py`):** `TruncatedSVD` projection (`200 x 64`) plus L2 normalization indexed in exact `faiss.IndexFlatIP` (inner product equals cosine similarity on unit vectors).
4. **Popularity Fallback (`candidates/popularity.py`):** Training-only global and per-category weighted popularity rankings supporting warm-user category fallback and cold-start/unknown-user global fallback.
5. **Hybrid Candidate Fusion (`candidates/candidate_fusion.py`):** Combines all four sources using weighted reciprocal-rank normalization (`1 / rank` per source; weights `cooccurrence=0.30`, `content=0.30`, `faiss=0.20`, `popularity=0.20`), deduplicates pairs, excludes seen items, and tracks contributing sources.
6. **LightGBM LambdaMART Ranking (`ranking/trainer.py`, `ranking/predictor.py`):** Trains `LGBMRanker(objective="lambdarank")` on 28 numerical features using a nested historical split inside the training period (`4,200` history events to `1,400` label events) with validation early stopping (`best_iteration = 2`). Inference is strictly separated from training.
7. **Post-Processing (`postprocessing/recommendation_postprocessor.py`):** Removes invalid and previously seen items, deduplicates, enforces `max_per_category` diversity caps, selects `top_n`, and fills remaining slots with popularity fallback while keeping score semantics separated (`score_type` is `"lightgbm"` or `"popularity"`, with unavailable scores returned as JSON `null`, never `0`).

---

## Offline Evaluation Methodology and Verified Results

Implemented under `backend/src/recommender/evaluation/` using the untouched chronological test split (`test_events.parquet`):
- **Evaluation Task (`unseen_item_recommendation`):** Because the serving pipeline excludes previously seen training items, the 159 test-period `(user_id, item_id)` pairs already present in `train_events.parquet` are excluded from eligible ground-truth labels (851 raw test pairs -> 692 eligible unseen pairs across 336 users). The original `test_events.parquet` file is never modified.
- **Relevance Definitions:** Repeated test events per `(user_id, item_id)` are collapsed into a single label using the strongest event: binary (`1` if interacted, `0` otherwise) and graded (`view=1`, `cart=2`, `purchase=3`).
- **Zero-Positive Convention:** Users with zero eligible unseen test items receive `0.0` (never `1.0`). Results are reported separately for all 500 users and the 336 eligible positive users.

### Verified Unseen-Item Results (`n = 336` Eligible Users, `top_n = 10`, `max_per_category = 3`)

| Strategy | P@10 | R@10 | MAP@10 | NDCG@10 | Catalogue Coverage@10 | Avg Category Diversity@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity baseline | 0.0187 | 0.0835 | 0.0411 | 0.0608 | 21.0% (42/200) | 0.4076 |
| Hybrid candidates | 0.0155 | 0.0705 | 0.0335 | 0.0524 | 97.0% (194/200) | 0.4076 |
| LightGBM ranked | 0.0137 | 0.0600 | 0.0289 | 0.0471 | 87.5% (175/200) | 0.4138 |

**Key Findings:**
- On this small synthetic dataset, `popularity_baseline` achieved higher offline accuracy (`NDCG@10 = 0.0608`), while `hybrid_candidates` (`97.0%`) and `lightgbm_ranked` (`87.5%`) covered a substantially larger share of the product catalogue than popularity (`21.0%`).
- LightGBM did not outperform popularity on raw offline accuracy due to early stopping at iteration `2` on sparse synthetic labels.
- Only `2` of the `31` cold-start users had eligible unseen test positives (all strategies scored `0.0` on those 2 users), so no statistical conclusions can be drawn for the cold-start segment.

---

## Project Structure

```text
E-Commerce Product Recommendation Engine/
|-- backend/
|   |-- api/                 # FastAPI app, lifespan, routes, Pydantic schemas
|   |-- scripts/             # Reproducible data, feature, index and training CLIs
|   |-- src/recommender/     # config, data, features, candidates, ranking, postprocessing, services, evaluation, utils
|   |-- tests/               # Pytest unit, integration, leakage and API tests (155 tests)
|   |-- pytest.ini
|   `-- requirements.txt
|-- frontend/
|   |-- public/images/       # 46 local SVG product and category fallback assets
|   |-- src/                 # React pages, components, API services, CSS, Vitest suite (11 tests)
|   |-- package.json
|   `-- vite.config.js
|-- data/                    # raw/, processed/ (gitignored), sample/ (tracked)
|-- artifacts/               # models/, indexes/, features/, evaluation/ (gitignored)
|-- docs/                    # Full phase-by-phase technical documentation and validation log
|-- images/                  # Application screenshots linked directly in this README
|-- .env.example             # Safe environment configuration template (no secrets)
|-- .gitignore
`-- README.md
```

---

## Installation and Local Setup (Windows PowerShell)

### Prerequisites
- Python 3.10.8 (or compatible Python 3.10.x)
- Node.js 24.12.0 (or compatible LTS Node.js) and npm

### 1. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..
```

### 2. Environment Configuration
Copy `.env.example` to `.env` if you wish to override default local settings. Never commit `.env` to version control.
```powershell
Copy-Item .env.example .env
```

### 3. Generate Synthetic Data, Features, Indexes and Trained Model
```powershell
$env:PYTHONPATH = "backend\src"
backend\.venv\Scripts\python.exe backend\scripts\prepare_data.py
backend\.venv\Scripts\python.exe backend\scripts\build_features.py
backend\.venv\Scripts\python.exe backend\scripts\build_cooccurrence.py
backend\.venv\Scripts\python.exe backend\scripts\build_content_similarity.py
backend\.venv\Scripts\python.exe backend\scripts\build_faiss_index.py
backend\.venv\Scripts\python.exe backend\scripts\build_popularity.py
backend\.venv\Scripts\python.exe backend\scripts\build_hybrid_candidates.py
backend\.venv\Scripts\python.exe backend\scripts\build_ranking_dataset.py
backend\.venv\Scripts\python.exe backend\scripts\train_ranker.py
```

### 4. Frontend Setup
```powershell
npm install --prefix frontend
```

---

## Running the Application

### Start FastAPI Backend
```powershell
$env:PYTHONPATH = "backend\src;backend"
backend\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
```
- Health endpoint: `http://127.0.0.1:8000/health`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### Start React Frontend (in a second terminal)
```powershell
npm run dev --prefix frontend
```
- Web application: `http://127.0.0.1:5173`

---

## Running Tests and Offline Evaluation

```powershell
# Backend test suite (155 Pytest tests)
backend\.venv\Scripts\pytest.exe backend\tests -c backend\pytest.ini

# Frontend test suite (11 Vitest tests)
npm run test --prefix frontend

# Frontend production build
npm run build --prefix frontend

# Reproducible offline unseen-item evaluation
$env:PYTHONPATH = "backend\src"
backend\.venv\Scripts\python.exe -m recommender.evaluation.evaluation_runner
```

---

## Data Leakage Prevention, Security and Privacy

- **Zero Real Customer Data:** All users, products, and interactions are synthetically generated.
- **Zero Hardcoded Credentials:** Configuration is driven by environment variables via `.env` (excluded by `.gitignore`) with safe local defaults in `.env.example`.
- **Temporal Isolation:** Strict chronological splitting (`max(train.ts) < min(val.ts) < min(test.ts)`) plus automated monkeypatch tests verifying that test-period events never enter candidate generation, feature engineering, popularity tables, or training.
- **Safe API Serving:** CORS restricted to configured local origins (never `*`), directory traversal blocked in `utils/paths.py`, no internal paths or stack traces in API error responses, and `NaN`/`Infinity` converted to JSON `null`.

---

## Known Limitations and Future Improvements

### Known Limitations
- Small synthetic dataset (`500` users, `200` items, `8,000` events); offline metrics reflect synthetic behaviour only and do not establish real-world business impact.
- LightGBM stopped early at iteration `2` due to sparse positive labels; cold-start users with identical zero historical features receive tied LightGBM scores.
- Brand diversity caps and epsilon-greedy exploration are configured in settings but not yet enabled in the serving post-processor.

### Future Improvements
- Train and evaluate on a larger public e-commerce dataset (such as RetailRocket or Amazon Reviews).
- Add recency-weighted and session-level ranking features.
- Enable brand diversity limits and offline epsilon-greedy exploration simulation.
- Add Docker containerization and GitHub Actions CI workflows.

---

## Technical Documentation

Full phase-by-phase technical architecture, data dictionary, algorithm notes, and execution logs are available in [docs/README.md](docs/README.md).
