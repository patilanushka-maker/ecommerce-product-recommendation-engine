# Data Pipeline — Phase 3 (Generation, Loading, Validation & Summary)

> **Status:** Implemented in Phase 3 (`backend/src/recommender/data/`).

## 1. Pipeline Flow

```text
SyntheticDataConfig (seed=42 from settings.py)
  -> recommender.data.generator.generate_synthetic_datasets()
  -> recommender.data.generator.save_datasets()
       ├── data/raw/{users,items,events}.csv     (500 users, 200 items, 8,000 events; gitignored)
       └── data/sample/{users,items,events}.csv  (30 users, 25 items, 250 events; inspectable)
  -> recommender.data.loader.load_all_datasets()
  -> recommender.data.validator.validate_all()
  -> recommender.data.summary.summarize_datasets()
```

## 2. How Synthetic Data Is Generated (`generator.py`)

1. **Deterministic RNG:** Uses `numpy.random.default_rng(config.random_seed)` (default `42` from `Settings.random_seed`). Running generation twice with the same seed yields byte-identical CSV files (`SHA-256` verified).
2. **Users:** Generates `num_users` records with synthetic age groups, cities, and registration dates preceding the event window.
3. **Products:** Generates `num_items` products balanced evenly across 5 categories (`Books`, `Electronics`, `Fashion`, `Home and Kitchen`, `Sports`) with realistic positive prices, brands, descriptions, and keyword tags.
4. **Realistic Interaction Funnel:**
   - Reserves ~5% of users and ~5% of items as cold-start entities with zero events so later phases can test cold-start behavior.
   - Assigns each active user a preferred category (75% in-category browsing, 25% cross-category discovery) and skewed activity levels (log-normal).
   - Models realistic sequential funnels (`view` -> 28% chance of `cart` -> 45% chance of `purchase`) over a 90-day UTC window (`2025-01-01` to `2025-03-31`).
   - Prevents exact duplicate `(user_id, item_id, event, ts)` timestamps and sorts events chronologically.

## 3. Phase 4: Implicit Feedback & Chronological Preparation

### What Is Implicit Feedback?
In e-commerce, shoppers rarely leave star ratings on every item they browse. Instead, their everyday actions provide **implicit feedback** — indirect signals of interest:

| Event | Weight | Why This Weight? |
| :--- | :---: | :--- |
| `view` | `1` | Casual browsing — weak interest signal |
| `cart` | `3` | Added to shopping cart — strong purchase intent |
| `purchase` | `5` | Completed order — strongest confirmed preference |

### How Interaction Strength Is Calculated
For each `(user_id, item_id)` pair in the training split, we sum the weights of all actions that user took on that product while keeping the original `event` column intact.

**Simple Example:**
Suppose user `U0001` interacts with product `I0010` three times:
- `view` (`1`) + `cart` (`3`) + `purchase` (`5`) = **Interaction Strength `9`**, **Interaction Count `3`**.

### Why Chronological Splitting Matters (and What Data Leakage Looks Like)
We split `events.csv` strictly by timestamp into **70% Train / 15% Validation / 15% Test** — never randomly shuffled:
- **Train:** `2025-01-01T00:16:10Z` -> `2025-03-04T10:31:57Z` (`5,600` events)
- **Validation:** `2025-03-04T10:51:29Z` -> `2025-03-18T01:22:37Z` (`1,200` events)
- **Test:** `2025-03-18T01:22:40Z` -> `2025-03-31T22:57:30Z` (`1,200` events)

**Identical Timestamp Rule:** Cutoffs are placed strictly *between* distinct timestamps so rows sharing the exact same timestamp are never split across two datasets.

**Simple Data Leakage Example:**
Suppose a user bought headphones on March 20 and we want to test whether our model can predict March 20 purchases. If we randomly shuffled events and let that March 20 purchase sneak into the training features (such as popularity or user-item interaction strength), the model would "cheat" by already knowing the future answer — making offline accuracy look great while failing on real future shoppers. Computing `train_interactions.parquet` strictly from `train_events` eliminates this leakage.

### Processed Storage (`data/processed/`)
- `data/processed/train_events.parquet`
- `data/processed/validation_events.parquet`
- `data/processed/test_events.parquet`
- `data/processed/train_interactions.parquet`

## 4. Commands to Generate, Prepare, and Inspect Datasets

```powershell
# Phase 3: Generate and validate raw + sample CSV datasets
backend\.venv\Scripts\python.exe backend\scripts\generate_data.py

# Phase 4: Run chronological split, implicit feedback, and save Parquet outputs
backend\.venv\Scripts\python.exe backend\scripts\prepare_data.py

# Run all backend tests (Phases 2–4)
backend\.venv\Scripts\pytest.exe backend\tests -c backend\pytest.ini
```
