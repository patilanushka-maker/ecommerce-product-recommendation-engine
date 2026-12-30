"""Simple, testable interaction statistics computed on a single split (e.g. training only)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from recommender.features.implicit_feedback import aggregate_user_item_interactions


def interactions_per_user(events_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total interactions and unique products interacted with per user."""
    if events_df.empty:
        raise ValueError("events_df is empty; cannot compute per-user statistics.")
    required = {"user_id", "item_id"}
    missing = sorted(required - set(events_df.columns))
    if missing:
        raise ValueError(f"events_df is missing required columns: {missing}.")

    return (
        events_df.groupby("user_id", as_index=False)
        .agg(
            interaction_count=("item_id", "count"),
            unique_products=("item_id", "nunique"),
        )
        .sort_values("user_id", kind="mergesort")
        .reset_index(drop=True)
    )


def interactions_per_product(events_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total interactions and unique users interacting with each product."""
    if events_df.empty:
        raise ValueError("events_df is empty; cannot compute per-product statistics.")
    required = {"user_id", "item_id"}
    missing = sorted(required - set(events_df.columns))
    if missing:
        raise ValueError(f"events_df is missing required columns: {missing}.")

    return (
        events_df.groupby("item_id", as_index=False)
        .agg(
            interaction_count=("user_id", "count"),
            unique_users=("user_id", "nunique"),
        )
        .sort_values("item_id", kind="mergesort")
        .reset_index(drop=True)
    )


def event_distribution(events_df: pd.DataFrame) -> dict[str, int]:
    """Return a sorted mapping of event type -> count."""
    if events_df.empty:
        raise ValueError("events_df is empty; cannot compute event distribution.")
    if "event" not in events_df.columns:
        raise ValueError("events_df must contain an 'event' column.")

    return {
        str(evt): int(cnt)
        for evt, cnt in events_df["event"].value_counts().sort_index().items()
    }


def average_interaction_strength(interactions_df: pd.DataFrame) -> float:
    """Compute the mean ``interaction_strength`` across user-product pairs."""
    if interactions_df.empty:
        raise ValueError("interactions_df is empty; cannot compute average strength.")
    if "interaction_strength" not in interactions_df.columns:
        raise ValueError("interactions_df must contain an 'interaction_strength' column.")

    return float(interactions_df["interaction_strength"].mean())


def compute_interaction_statistics(
    events_df: pd.DataFrame,
    interactions_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute a readable dictionary of interaction statistics for a dataset split.

    Always pass training-only events when computing training statistics to avoid
    data leakage from validation or test splits.
    """
    user_stats = interactions_per_user(events_df)
    product_stats = interactions_per_product(events_df)
    agg_df = (
        interactions_df
        if interactions_df is not None
        else aggregate_user_item_interactions(events_df)
    )

    return {
        "total_events": int(len(events_df)),
        "total_user_item_pairs": int(len(agg_df)),
        "unique_users": int(len(user_stats)),
        "unique_products": int(len(product_stats)),
        "avg_interactions_per_user": round(float(user_stats["interaction_count"].mean()), 4),
        "avg_unique_products_per_user": round(float(user_stats["unique_products"].mean()), 4),
        "avg_interactions_per_product": round(float(product_stats["interaction_count"].mean()), 4),
        "avg_unique_users_per_product": round(float(product_stats["unique_users"].mean()), 4),
        "event_distribution": event_distribution(events_df),
        "average_interaction_strength": round(average_interaction_strength(agg_df), 4),
    }
