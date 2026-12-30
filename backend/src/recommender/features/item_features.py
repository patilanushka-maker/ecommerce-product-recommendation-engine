"""Product (item) feature engineering computed strictly from training interactions.

Every product in ``items.csv`` is preserved with all original catalog columns.
Products with no training interactions (cold-start products) receive 0 for all
interaction counts and 0.0 for ``average_interaction_strength``.
"""

from __future__ import annotations

import pandas as pd

from recommender.config.constants import (
    EVENT_CART,
    EVENT_PURCHASE,
    EVENT_VIEW,
    ITEMS_REQUIRED_COLUMNS,
)
from recommender.features.implicit_feedback import add_implicit_feedback_weights

ITEM_FEATURE_COLUMNS: tuple[str, ...] = (
    "item_id",
    "title",
    "category",
    "brand",
    "price",
    "desc_text",
    "tags",
    "total_interactions",
    "unique_users",
    "total_views",
    "total_carts",
    "total_purchases",
    "average_interaction_strength",
)


def build_item_features(
    items_df: pd.DataFrame,
    train_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build product-level features using catalog metadata and training events only.

    Args:
        items_df: Full product catalog DataFrame (never modified in place).
        train_events_df: Training-split interaction events DataFrame.

    Returns:
        DataFrame with one row per product in ``items_df``.
    """
    missing_item_cols = [c for c in ITEMS_REQUIRED_COLUMNS if c not in items_df.columns]
    if missing_item_cols:
        raise ValueError(f"items_df is missing required columns: {missing_item_cols}.")
    if items_df.empty:
        raise ValueError("items_df is empty; cannot build item features.")

    base = items_df[list(ITEMS_REQUIRED_COLUMNS)].copy()
    base["price"] = pd.to_numeric(base["price"], errors="raise").astype(float)

    if train_events_df.empty:
        for col in (
            "total_interactions",
            "unique_users",
            "total_views",
            "total_carts",
            "total_purchases",
        ):
            base[col] = 0
        base["average_interaction_strength"] = 0.0
        return base[list(ITEM_FEATURE_COLUMNS)].reset_index(drop=True)

    weighted_events = (
        train_events_df.copy()
        if "event_weight" in train_events_df.columns
        else add_implicit_feedback_weights(train_events_df)
    )

    weighted_events["_is_view"] = (weighted_events["event"] == EVENT_VIEW).astype(int)
    weighted_events["_is_cart"] = (weighted_events["event"] == EVENT_CART).astype(int)
    weighted_events["_is_purchase"] = (weighted_events["event"] == EVENT_PURCHASE).astype(int)

    item_agg = (
        weighted_events.groupby("item_id", as_index=False)
        .agg(
            total_interactions=("user_id", "count"),
            unique_users=("user_id", "nunique"),
            total_views=("_is_view", "sum"),
            total_carts=("_is_cart", "sum"),
            total_purchases=("_is_purchase", "sum"),
            average_interaction_strength=("event_weight", "mean"),
        )
    )

    # Left join preserves cold-start items with zero training interactions
    merged = base.merge(item_agg, on="item_id", how="left")

    int_cols = (
        "total_interactions",
        "unique_users",
        "total_views",
        "total_carts",
        "total_purchases",
    )
    for col in int_cols:
        merged[col] = merged[col].fillna(0).astype(int)

    merged["average_interaction_strength"] = (
        merged["average_interaction_strength"].fillna(0.0).round(4).astype(float)
    )

    return merged[list(ITEM_FEATURE_COLUMNS)].reset_index(drop=True)
