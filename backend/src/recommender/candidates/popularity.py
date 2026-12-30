"""Global and category-level product popularity built strictly from training events.

Popularity methodology:
    Uses the existing implicit feedback event weights:
        view = 1, cart = 3, purchase = 5

    For each catalogue product:
        popularity_score = total weighted interaction strength across training events

    Products with zero training interactions are preserved with 0 counts and
    popularity_score = 0.0. Ties are broken deterministically by ascending item_id.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from recommender.config.constants import EVENT_CART, EVENT_PURCHASE, EVENT_VIEW
from recommender.features.implicit_feedback import add_implicit_feedback_weights
from recommender.utils.paths import ensure_directory

POPULARITY_COLUMNS: tuple[str, ...] = (
    "item_id",
    "category",
    "total_interactions",
    "view_count",
    "cart_count",
    "purchase_count",
    "unique_users",
    "popularity_score",
    "global_rank",
    "category_rank",
)


def _empty_popularity_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": pd.Series(dtype="string"),
            "category": pd.Series(dtype="string"),
            "total_interactions": pd.Series(dtype="int64"),
            "view_count": pd.Series(dtype="int64"),
            "cart_count": pd.Series(dtype="int64"),
            "purchase_count": pd.Series(dtype="int64"),
            "unique_users": pd.Series(dtype="int64"),
            "popularity_score": pd.Series(dtype="float64"),
            "global_rank": pd.Series(dtype="int64"),
            "category_rank": pd.Series(dtype="int64"),
        }
    )


def compute_product_popularity(
    items_df: pd.DataFrame,
    train_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute global and per-category popularity rankings from training events only.

    Args:
        items_df: Product catalogue containing at least ``item_id`` and ``category``.
        train_events_df: Training-period events containing ``user_id``, ``item_id``,
            and ``event`` (plus optional ``event_weight``).

    Returns:
        DataFrame with one row per catalogue product, sorted by ``global_rank``.
    """
    required_items = {"item_id", "category"}
    missing_items = sorted(required_items - set(items_df.columns))
    if missing_items:
        raise ValueError(f"items_df is missing required columns: {missing_items}.")

    if items_df.empty:
        return _empty_popularity_df()

    if items_df["item_id"].astype(str).duplicated().any():
        raise ValueError("items_df contains duplicate item_id values.")

    base = items_df[["item_id", "category"]].copy()
    base["item_id"] = base["item_id"].astype(str)
    base["category"] = base["category"].astype(str)

    if train_events_df.empty:
        merged = base.copy()
        for col in (
            "total_interactions",
            "view_count",
            "cart_count",
            "purchase_count",
            "unique_users",
        ):
            merged[col] = 0
        merged["popularity_score"] = 0.0
    else:
        required_events = {"user_id", "item_id", "event"}
        missing_events = sorted(required_events - set(train_events_df.columns))
        if missing_events:
            raise ValueError(
                f"train_events_df is missing required columns: {missing_events}."
            )

        weighted = (
            train_events_df.copy()
            if "event_weight" in train_events_df.columns
            else add_implicit_feedback_weights(train_events_df)
        )
        weighted["item_id"] = weighted["item_id"].astype(str)
        weighted["user_id"] = weighted["user_id"].astype(str)
        weighted["_is_view"] = (weighted["event"] == EVENT_VIEW).astype(int)
        weighted["_is_cart"] = (weighted["event"] == EVENT_CART).astype(int)
        weighted["_is_purchase"] = (weighted["event"] == EVENT_PURCHASE).astype(int)

        agg = weighted.groupby("item_id", as_index=False).agg(
            total_interactions=("event_weight", "count"),
            view_count=("_is_view", "sum"),
            cart_count=("_is_cart", "sum"),
            purchase_count=("_is_purchase", "sum"),
            unique_users=("user_id", "nunique"),
            popularity_score=("event_weight", "sum"),
        )

        # Left join keeps all catalogue products (including zero-interaction items)
        merged = base.merge(agg, on="item_id", how="left")
        for col in (
            "total_interactions",
            "view_count",
            "cart_count",
            "purchase_count",
            "unique_users",
        ):
            merged[col] = merged[col].fillna(0).astype(int)
        merged["popularity_score"] = merged["popularity_score"].fillna(0.0).astype(float)

    # Deterministic global rank: descending popularity_score, then ascending item_id
    merged = merged.sort_values(
        by=["popularity_score", "item_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    merged["global_rank"] = range(1, len(merged) + 1)

    # Deterministic category rank: descending popularity_score, then ascending item_id within category
    merged["category_rank"] = (
        merged.groupby("category", sort=False).cumcount() + 1
    ).astype(int)

    return merged[list(POPULARITY_COLUMNS)]


def save_product_popularity(
    popularity_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Persist product popularity table as Parquet."""
    path = Path(output_path)
    ensure_directory(path.parent)
    popularity_df.to_parquet(path, index=False)
    return path


def load_product_popularity(file_path: Path | str) -> pd.DataFrame:
    """Load persisted product popularity Parquet artifact."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Popularity artifact not found: '{path}'.")
    return pd.read_parquet(path)
