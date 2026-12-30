# Data Dictionary (Phase 3)

> **Status:** Implemented and validated in Phase 3 using synthetic data only (zero real customer PII).

## 1. `users.csv`

| Column | Type | Required | Description & Constraints |
| :--- | :--- | :-: | :--- |
| `user_id` | `string` | Yes | Unique synthetic user identifier (`U0001`..`U0500`). Non-null, unique. |
| `age_group` | `string` | Yes | Synthetic demographic bucket: `18-24`, `25-34`, `35-44`, `45-54`, `55+`. |
| `location` | `string` | Yes | Synthetic city name (e.g., Bengaluru, Mumbai, Delhi, Hyderabad, Pune). |
| `registration_date` | `date (YYYY-MM-DD)` | Yes | Valid ISO date prior to the interaction window (`2024-07-05` to `2024-12-31`). |

## 2. `items.csv`

| Column | Type | Required | Description & Constraints |
| :--- | :--- | :-: | :--- |
| `item_id` | `string` | Yes | Unique synthetic product identifier (`I0001`..`I0200`). Non-null, unique. |
| `title` | `string` | Yes | Human-readable synthetic product title. Non-null, non-empty. |
| `category` | `string` | Yes | One of: `Books`, `Electronics`, `Fashion`, `Home and Kitchen`, `Sports`. |
| `brand` | `string` | Yes | Synthetic brand name associated with the category. Non-null, non-empty. |
| `price` | `float64` | Yes | Strictly positive numeric price (`> 0.0`), rounded to 2 decimal places. |
| `desc_text` | `string` | Optional | Product description text (empty values flagged as warnings downstream). |
| `tags` | `string` | Yes | Space-separated keywords (category, brand, attributes) for future TF-IDF features. |

## 3. `events.csv`

| Column | Type | Required | Description & Constraints |
| :--- | :--- | :-: | :--- |
| `user_id` | `string` | Yes | Foreign key referencing `users.csv:user_id`. |
| `item_id` | `string` | Yes | Foreign key referencing `items.csv:item_id`. |
| `event` | `string` | Yes | Preserved raw interaction type: `view`, `cart`, or `purchase`. |
| `ts` | `ISO-8601 UTC` | Yes | Event timestamp (`YYYY-MM-DDTHH:MM:SSZ`), chronologically ordered. |

### Implicit Feedback Weight Mapping (Reference for Later Phases)
The raw `event` column is **always preserved** in `events.csv`. Downstream phases map events to implicit weights:
- `view` = `1`
- `cart` = `3`
- `purchase` = `5`
