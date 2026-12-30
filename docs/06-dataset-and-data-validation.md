# Dataset Storage & Data Validation Rules (Phase 3)

> **Status:** Implemented in `backend/src/recommender/data/loader.py` and `validator.py`.

## 1. Storage Locations

| Location | Contents | Git Tracking | Purpose |
| :--- | :--- | :--- | :--- |
| `data/raw/` | `users.csv` (500), `items.csv` (200), `events.csv` (8,000) | Ignored by `.gitignore` | Primary reproducible synthetic dataset (never modified downstream) |
| `data/sample/` | `users.csv` (30), `items.csv` (25), `events.csv` (250) | Trackable small sample | Easy manual inspection and lightweight integration checks |
| `data/processed/` | `train_events.parquet`, `validation_events.parquet`, `test_events.parquet`, `train_interactions.parquet`, `user_features.parquet`, `item_features.parquet`, `interaction_features.parquet` | Ignored by `.gitignore` | Chronologically split events, training-only interactions, and validated feature tables |

## 2. Safe Loading Rules (`loader.py`)

- `load_users(path)`, `load_items(path)`, `load_events(path)`, and `load_all_datasets(dir)`:
  - Raise `FileNotFoundError` with the exact missing file path.
  - Raise `ValueError` for empty files, malformed CSVs (`ParserError`), zero-row files, or missing required columns.
  - Explicitly read IDs (`user_id`, `item_id`) and text columns as strings to preserve formatting (`U0001`, `I0001`).

## 3. Validation Rules (`validator.py`)

Validation returns a structured `ValidationResult(errors, warnings)` and **never silently deletes invalid records**. Callers can inspect `result.errors` or call `result.raise_if_invalid()` (`DataValidationError`).

### Users Validation (`validate_users`)
- Required columns exist: `user_id`, `age_group`, `location`, `registration_date`.
- `user_id` is non-null, non-blank, and strictly unique.
- `registration_date` parses cleanly as a valid date.

### Products Validation (`validate_items`)
- Required columns exist: `item_id`, `title`, `category`, `brand`, `price`, `desc_text`, `tags`.
- `item_id` is non-null, non-blank, and strictly unique.
- `title`, `category`, `brand`, and `tags` are non-null and non-blank.
- `price` is numeric and strictly positive (`> 0`).
- Empty `desc_text` values are surfaced as explicit warnings (never silently dropped).

### Events Validation (`validate_events`)
- Required columns exist: `user_id`, `item_id`, `event`, `ts`.
- `user_id` and `item_id` are non-null and non-blank.
- `event` values belong to `{"view", "cart", "purchase"}`.
- `ts` parses cleanly as valid UTC timestamps.
- Referential integrity: every `user_id` exists in `users.csv` and every `item_id` exists in `items.csv`.
- **Duplicate Rule:** Exact duplicate rows sharing `(user_id, item_id, event, ts)` are flagged as validation errors by default (`allow_exact_duplicates=False`), never silently deleted.

### Feature Table Validation (`feature_validator.py`)
- Verifies required columns and uniqueness of `user_id` (`user_features`), `item_id` (`item_features`), and `(user_id, item_id)` (`interaction_features`).
- Verifies all interaction counts and `account_age_days` are non-negative integers, `price > 0`, and strengths are non-negative finite floats.
- Verifies catalog completeness: every user in `users.csv` exists in `user_features` and every product in `items.csv` exists in `item_features`.
- Never silently deletes invalid records.
