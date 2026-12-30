# 04 — Data Flow

> **Status:** Planning Phase (Phase 1). Describes the planned stage-by-stage data movement across offline training and online inference.

## 1. End-to-End Offline Training Data Flow

```mermaid
flowchart LR
    RAW[data/raw/<br/>events.csv, items.csv] --> VAL[Validation & Cleaning]
    VAL --> SPLIT[Chronological Split<br/>train / val / test]
    SPLIT --> FB[Implicit Feedback<br/>view=1, cart=3, purchase=5]
    FB --> FEAT[Feature Store<br/>artifacts/features/]
    FB --> CAND[Retrieval Indexes<br/>Co-occ, TF-IDF, FAISS<br/>artifacts/indexes/]
    FEAT --> RANK_DATA[Ranking Dataset<br/>User-grouped Pos/Neg Pairs]
    CAND --> RANK_DATA
    RANK_DATA --> LGBM[LightGBM LambdaMART<br/>artifacts/models/]
    LGBM --> EVAL[Offline Evaluation &<br/>Bandit Simulation<br/>artifacts/evaluation/]
```

### Stage-by-Stage Transformation Table

| Stage | Input | Transformation | Output |
| :--- | :--- | :--- | :--- |
| 1. Ingestion | `data/raw/events.csv`, `data/raw/items.csv` | Parse CSVs with explicit dtypes and UTC timestamp parsing. | Raw DataFrames |
| 2. Validation & Cleaning | Raw DataFrames | Check required columns, drop/flag nulls, enforce valid event enum (`view`, `cart`, `purchase`), verify `item_id` referential integrity against catalog, deduplicate exact duplicate events. | Validated Parquet files in `data/processed/` & SQLite tables |
| 3. Chronological Split | Validated `events` | Sort ascending by `ts`; split by timestamp quantiles (e.g., 70% train / 15% val / 15% test). | `train_events`, `val_events`, `test_events` |
| 4. Implicit Feedback | Split event tables | Map `view -> 1`, `cart -> 3`, `purchase -> 5`; aggregate per `(user_id, item_id)` within training window. | Weighted interaction table |
| 5. Feature Engineering | `train_events` + `items` | Compute user stats, item stats, price buckets, and text vectors strictly from training history. | `user_features.parquet`, `item_features.parquet` |
| 6. Candidate Indexes | `train_events` + `items` | Build item-item co-occurrence map, fit TF-IDF matrix on `title + tags`, project/normalize vectors into FAISS index, compute popularity lists. | Serialized indexes in `artifacts/indexes/` |
| 7. Ranking Training Data | `train_events` (history) + `val_events` (labels) | Positive labels = future `cart` / `purchase` events; sample negatives from candidate pool / non-interacted items; join user, item, and user-item cross features; group rows by `user_id`. | Grouped feature matrix `X`, relevance labels `y`, group sizes `q` |
| 8. Model Training | `(X, y, q)` | Train LightGBM LambdaMART optimizing `ndcg@5` and `ndcg@10`. | `lambdamart_model.txt` + `feature_manifest.json` |
| 9. Evaluation | `test_events` + full inference pipeline | Generate top-K recommendations per test user, compute `Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`, and run epsilon-greedy bandit simulation. | Metrics report in `artifacts/evaluation/` |

## 2. Online Serving Request/Response Data Flow

```mermaid
sequenceDiagram
    participant UI as React Frontend
    participant API as FastAPI (/recommend)
    participant SVC as RecommendationService
    participant GEN as Candidate Generators + Fusion
    participant RNK as LightGBM Ranker
    participant POST as Post-Processor

    UI->>API: GET /recommend?user_id=U123&recent_item=I45&k=10&epsilon=0.1
    API->>API: Validate params (Pydantic) & start timer
    API->>SVC: recommend(user_id, recent_item, k, epsilon)
    SVC->>GEN: Fetch candidates (Co-occ, TF-IDF, FAISS, Popularity)
    GEN-->>SVC: Fused deduplicated candidate list (top M items + source scores)
    SVC->>RNK: Build feature rows & predict LambdaMART scores
    RNK-->>SVC: Ranked (item_id, score) list
    SVC->>POST: Filter ineligible items, enforce category/brand caps, apply epsilon-greedy
    POST-->>SVC: Final top-K recommendations
    SVC-->>API: RecommendationResult + latency_ms
    API-->>UI: 200 OK JSON {user_id, recommendations, latency_ms}
```

## 3. Cold-Start Data Flows

- **Cold-Start User (no history in `user_features`):**
  - If `recent_item` is provided: retrieve similar items via Co-occurrence + TF-IDF + FAISS, blended with category popularity.
  - If `recent_item` is absent: serve global popularity fallback diversified across categories/brands, with optional epsilon-greedy exploration.
- **Cold-Start Product (new item in `items.csv` with zero interactions):**
  - Co-occurrence and popularity signals are 0, but TF-IDF and FAISS content vectors immediately surface the item alongside similar catalog items.
