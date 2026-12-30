# 07 — Dataset Planning

> **Status:** Planning Phase (Phase 1). No datasets have been downloaded or generated yet.

## 1. Required Dataset Schemas

The system operates on two primary datasets stored in `data/raw/` (and persisted in cleaned Parquet / SQLite form in `data/processed/`).

### A. User Interaction Dataset (`events.csv`)

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `user_id` | `string` | Non-null, non-empty, anonymized (no PII) | Unique identifier for a user |
| `item_id` | `string` | Non-null, must exist in `items.csv` | Unique identifier for a product |
| `event` | `string` | Enum: `{"view", "cart", "purchase"}` | Type of user interaction |
| `ts` | `int64` or ISO-8601 UTC | Non-null, valid timestamp, monotonic-sortable | Event occurrence timestamp |

**Initial Implicit Feedback Weights:**
- `view` = `1`
- `cart` = `3`
- `purchase` = `5`

### B. Product Catalog Dataset (`items.csv`)

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `item_id` | `string` | Non-null, unique primary key | Unique product identifier |
| `title` | `string` | Non-null, non-empty | Product display name |
| `category` | `string` | Non-null, non-empty | Product category (e.g., Electronics, Footwear) |
| `brand` | `string` | Non-null, non-empty | Manufacturer / brand name |
| `price` | `float64` | Non-null, strictly `> 0.0` | Unit price of the product |
| `desc_text` | `string` | Nullable (coerced to `""` if missing) | Product description text |
| `tags` | `string` | Non-null (space- or comma-separated keywords) | Searchable product tags |

## 2. Data Validation & Cleaning Rules

Before any feature engineering or modeling, the ingestion pipeline enforces:
1. **Schema Check:** Verify exact required columns exist; reject malformed files early.
2. **Identifier Consistency:** Trim whitespace, enforce consistent string formatting, and ensure `items.item_id` has no duplicates.
3. **Referential Integrity:** Drop or quarantine `events` rows whose `item_id` does not exist in `items.csv` (log exact count).
4. **Event Type Validation:** Reject/filter any `event` value outside `{"view", "cart", "purchase"}`.
5. **Timestamp Validation:** Parse timestamps to UTC epoch seconds/milliseconds; drop invalid or out-of-range timestamps.
6. **Missing-Value Handling:** Drop events with missing `user_id`, `item_id`, `event`, or `ts`; drop catalog rows missing `item_id`, `title`, `category`, `brand`, or valid `price > 0`.
7. **Duplicate Detection:** Deduplicate exact duplicate `(user_id, item_id, event, ts)` event rows and log duplicate counts.

## 3. Reproducible Synthetic Dataset Plan

If a public e-commerce dataset (such as RetailRocket or Amazon Reviews adapted to our schema) is not supplied, we will build a **deterministic synthetic data generator** (controlled by `RANDOM_SEED=42`) that produces realistic e-commerce behavior:
- **Catalog:** Realistic categories, brands, price distributions (log-normal per category), coherent titles, descriptions, and tags.
- **Users:** Latent category/brand preferences and price sensitivity segments so collaborative and content signals genuinely exist to be learned.
- **Session & Funnel Dynamics:** Realistic conversion funnels (`view` -> `cart` -> `purchase`) with power-law item popularity (long tail), item co-viewing bursts, and temporal drift across a multi-week timeline.
- **Cold-Start Slice:** Include a small subset of brand-new users and newly introduced products in the validation/test windows to explicitly test cold-start paths.
- **Sample Dataset (`data/sample/`):** A lightweight fixed subset (e.g., a few hundred users and items) committed for fast CI/unit tests.

## 4. Chronological Splitting & Leakage Prevention

Random train/test splits cause severe **data leakage** in recommender systems because future purchases would inform past co-occurrence and feature statistics.

We strictly enforce **chronological splitting** based on event timestamp `ts`:

```text
|------------- Train (70%) -------------|--- Val (15%) ---|--- Test (15%) ---|
t_min                                 t_1               t_2                t_max
```

- **Train (`ts <= t_1`):** Used to build user/item feature stores, co-occurrence tables, TF-IDF/FAISS indexes, popularity lists, and historical context.
- **Validation (`t_1 < ts <= t_2`):** Used for ranking model target labels (or early stopping / hyperparameter tuning).
- **Test (`ts > t_2`):** Strictly held out until final offline evaluation and bandit simulation.

**Leakage Guardrails:**
- No feature computed for the training split may inspect any event with `ts > t_1`.
- TF-IDF vocabulary and SVD/FAISS projections are fit only on catalog metadata available at training time (and never on test interactions).
- Automated unit tests will assert `max(train.ts) <= min(val.ts)` and `max(val.ts) <= min(test.ts)`.
