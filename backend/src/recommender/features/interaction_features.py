"""User-product interaction feature table built strictly from training events.

Summarizes every observed ``(user_id, item_id)`` pair in the training split:
- ``interaction_count``: Total events by this user on this product.
- ``interaction_strength``: Sum of implicit feedback weights (view=1, cart=3, purchase=5).
- ``view_count``, ``cart_count``, ``purchase_count``: Breakdown by event type.
- ``last_interaction_timestamp``: Most recent UTC timestamp for this pair.
"""

from __future__ import annotations

import pandas as pd

from recommender.config.constants import (
    EVENT_CART,
    EVENT_PURCHASE,
    EVENT_VIEW,
    EVENTS_REQUIRED_COLUMNS,
)
from recommender.features.implicit_feedback import add_implicit_feedback_weights

INTERACTION_FEATURE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "item_id",
    "interaction_count",
    "interaction_strength",
    "view_count",
    "cart_count",
    "purchase_count",
    "last_interaction_timestamp",
)


def build_interaction_features(train_events_df: pd.DataFrame) -> pd.DataFrame:
    """Create the user-product feature table from training interaction events only.

    Args:
        train_events_df: Training-split interaction events DataFrame.

    Returns:
        DataFrame with one unique row per ``(user_id, item_id)`` pair.
    """
    missing_cols = [c for c in EVENTS_REQUIRED_COLUMNS if c not in train_events_df.columns]
    if missing_cols:
        raise ValueError(f"train_events_df is missing required columns: {missing_cols}.")
    if train_events_df.empty:
        raise ValueError("train_events_df is empty; cannot build interaction features.")

    weighted = (
        train_events_df.copy()
        if "event_weight" in train_events_df.columns
        else add_implicit_feedback_weights(train_events_df)
    )

    weighted["_is_view"] = (weighted["event"] == EVENT_VIEW).astype(int)
    weighted["_is_cart"] = (weighted["event"] == EVENT_CART).astype(int)
    weighted["_is_purchase"] = (weighted["event"] == EVENT_PURCHASE).astype(int)

    features = (
        weighted.groupby(["user_id", "item_id"], as_index=False)
        .agg(
            interaction_count=("event_weight", "count"),
            interaction_strength=("event_weight", "sum"),
            view_count=("_is_view", "sum"),
            cart_count=("_is_cart", "sum"),
            purchase_count=("_is_purchase", "sum"),
            last_interaction_timestamp=("ts", "max"),
        )
        .sort_values(["user_id", "item_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    for col in ("interaction_count", "view_count", "cart_count", "purchase_count"):
        features[col] = features[col].astype(int)
    features["interaction_strength"] = features["interaction_strength"].astype(float)

    return features[list(INTERACTION_FEATURE_COLUMNS)]
