# 12 — Technical Decisions, Risks & Open Items

> **Status:** Updated after Phase 2. Captures approved Phase 1 decisions, verified Windows environment versions, and FAISS compatibility findings.

## 1. Architecture Decision Records (ADRs)

### ADR-01: `src/` Layout for Backend Python Package
- **Decision:** Place the core ML/DSA library under `backend/src/recommender/` separate from `backend/api/`.
- **Rationale:** Prevents accidental imports from the working directory, enforces clean separation between ML logic and HTTP serving, and simplifies Pytest execution.

### ADR-02: Parquet + SQLite Dual Storage
- **Decision:** Use Parquet for columnar feature tables and processed datasets, and SQLite for lightweight relational catalog/metadata lookups.
- **Rationale:** Parquet gives fast, typed Pandas/NumPy I/O with low disk overhead; SQLite provides structured querying without requiring an external database server.

### ADR-03: Dense Projection (TruncatedSVD) Before FAISS Indexing
- **Decision:** Convert high-dimensional sparse TF-IDF matrices to compact L2-normalized float32 dense vectors (via `TruncatedSVD`) before indexing in FAISS (`IndexFlatIP` / `IndexIVFFlat`).
- **Rationale:** FAISS operates on dense float32 arrays. Projecting sparse TF-IDF to $d \in [64, 128]$ preserves semantic similarity while keeping memory usage and query latency minimal.

### ADR-04: Explicit Separation of Training and Inference Code
- **Decision:** Split `recommender.ranking` into `dataset_builder.py`, `trainer.py`, and `predictor.py`, linked by a serialized `feature_manifest.json`.
- **Rationale:** Eliminates training/serving feature skew and allows FastAPI to load only lightweight inference dependencies.

### ADR-05: Supporting Product Catalog Endpoints for React Frontend
- **Decision (Proposed Enhancement):** In addition to the required `GET /health` and `GET /recommend`, plan read-only helper endpoints (`GET /items`, `GET /items/{item_id}`, and optionally `GET /users`) in FastAPI.
- **Rationale:** The React frontend requires displaying product details (title, category, brand, price, description, tags) on the Product Details page and allowing users to browse/pick items or switch sample `user_id`s.

### ADR-06: Vite for React Frontend Tooling
- **Decision (Proposed):** Scaffold the React + JavaScript + CSS frontend using Vite in Phase 10.
- **Rationale:** Fast local dev server, clean ES module support, minimal boilerplate, and standard `.env` support via `VITE_*` variables.

## 2. Technical Risks & Windows Compatibility Considerations

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| **`faiss-cpu` on Windows** | High | Official `faiss-cpu` wheels on Windows can be version-sensitive to Python versions (e.g., Python 3.10–3.12 work reliably; very new Python versions like 3.13/3.14 may lack prebuilt wheels). **Mitigation:** Verify the local Python version before Phase 2 and pin compatible versions of `numpy`, `scipy`, `scikit-learn`, `lightgbm`, and `faiss-cpu`. |
| **LightGBM OpenMP / C++ Runtime on Windows** | Medium | Prebuilt `lightgbm` wheels work out-of-the-box on Windows with standard MSVC runtime. Pin a stable `lightgbm>=4.x` release and verify import in Phase 2. |
| **Power-User Co-Occurrence Quadratic Blowup** | Medium | A user with thousands of views could generate $O(|H_u|^2)$ item pairs. **Mitigation:** Cap per-user history length $L$ (e.g., most recent 50–100 interactions) when computing co-occurrence pairs. |
| **Data Leakage Across Splits** | High | Computing popularity, TF-IDF, or user stats over the full dataset would invalidate evaluation. **Mitigation:** Enforce chronological split cutoffs and add automated Pytest assertions verifying timestamp boundaries. |
| **Cold-Start Ranking Degeneracy** | Medium | Unseen users have zero collaborative history. **Mitigation:** Dedicated fallback routing (`recent_item` similarity -> category popularity -> global popularity) + explicit cold-start tests. |
| **CORS & Local Port Conflicts** | Low | Frontend (`5173`) calling FastAPI (`8000`) requires explicit CORS middleware configured via `.env`. |

## 3. Verified Environment & Approved Decisions (Phase 2)

### Approved Decisions
1. Use the existing modular architecture and project structure.
2. Generate a reproducible synthetic e-commerce dataset in Phase 3 (`recommender.data.synthetic`).
3. Include read-only `GET /items`, `GET /items/{item_id}`, and `GET /users` alongside `GET /health` and `GET /recommend` in Phase 9.
4. Use **Vite + React** (JavaScript + CSS) for the independently manageable frontend.

### Verified Local Environment (Windows)
- **OS:** Microsoft Windows NT `10.0.26300.0` (Windows 11 x86_64)
- **Python:** `3.10.8` (isolated virtual environment at `backend/.venv`)
- **Node.js / npm:** `v24.12.0` / `11.6.2`
- **FAISS Compatibility Result:** `faiss-cpu==1.16.1` installed cleanly via prebuilt Windows wheel (`cp310-win_amd64`) alongside `numpy==2.2.6`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `lightgbm==4.7.0`, and `pyarrow==19.0.1`. `faiss.IndexFlatIP` vector add + search verified successfully with zero compatibility errors.
