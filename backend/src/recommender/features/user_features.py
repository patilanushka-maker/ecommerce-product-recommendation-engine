"""User feature engineering computed strictly from training interactions.

Every user in ``users.csv`` is preserved in the output table. Users with no
training interactions (cold-start users) receive 0 for all interaction counts
and 0.0 for ``average_interaction_strength``.

Reference date for ``account_age_days``:
    By default, ``reference_date`` is the latest timestamp present in
    ``train_events_df`` (normalized to UTC date). Using the end of the training
    window keeps account age deterministic and prevents future data leakage.
"""

from __future__ import annotations

import pandas as pd

from recommender.config.constants import (
    EVENT_CART,
    EVENT_PURCHASE,
    EVENT_VIEW,
    USERS_REQUIRED_COLUMNS,
)
from recommender.features.implicit_feedback import add_implicit_feedback_weights

USER_FEATURE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "age_group",
    "location",
    "registration_date",
    "account_age_days",
    "total_interactions",
    "unique_products_interacted",
    "total_views",
    "total_carts",
    "total_purchases",
    "average_interaction_strength",
)


def build_user_features(
    users_df: pd.DataFrame,
    train_events_df: pd.DataFrame,
    *,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build user-level features using original user profiles and training events only.

    Args:
        users_df: Full user catalog DataFrame (never modified in place).
        train_events_df: Training-split interaction events DataFrame.
        reference_date: Optional UTC date string or Timestamp used to compute
            ``account_age_days``. Defaults to ``max(train_events_df["ts"])``.

    Returns:
        DataFrame with one row per user in ``users_df``.
    """
    missing_user_cols = [c for c in USERS_REQUIRED_COLUMNS if c not in users_df.columns]
    if missing_user_cols:
        raise ValueError(f"users_df is missing required columns: {missing_user_cols}.")
    if users_df.empty:
        raise ValueError("users_df is empty; cannot build user features.")

    # Ensure we have event_weight without mutating the caller's DataFrame
    if train_events_df.empty:
        weighted_events = pd.DataFrame(
            columns=["user_id", "item_id", "event", "ts", "event_weight"]
        )
    elif "event_weight" in train_events_df.columns:
        weighted_events = train_events_df.copy()
    else:
        weighted_events = add_implicit_feedback_weights(train_events_df)

    # Determine deterministic reference date for account_age_days
    if reference_date is not None:
        ref_ts = pd.to_datetime(reference_date, utc=True)
    elif not weighted_events.empty and "ts" in weighted_events.columns:
        ref_ts = pd.to_datetime(weighted_events["ts"], utc=True).max()
    else:
        ref_ts = pd.to_datetime(users_df["registration_date"], utc=True).max()

    ref_date_midnight = ref_ts.normalize()

    base = users_df[list(USERS_REQUIRED_COLUMNS)].copy()
    reg_dates = pd.to_datetime(base["registration_date"], errors="coerce", utc=True)
    if reg_dates.isna().any():
        raise ValueError("users_df contains invalid registration_date values.")

    base["account_age_days"] = (
        (ref_date_midnight - reg_dates.dt.normalize()).dt.days.clip(lower=0).astype(int)
    )

    if weighted_events.empty:
        for col in (
            "total_interactions",
            "unique_products_interacted",
            "total_views",
            "total_carts",
            "total_purchases",
        ):
            base[col] = 0
        base["average_interaction_strength"] = 0.0
        return base[list(USER_FEATURE_COLUMNS)].reset_index(drop=True)

    # Compute per-user interaction aggregates from training events only
    weighted_events["_is_view"] = (weighted_events["event"] == EVENT_VIEW).astype(int)
    weighted_events["_is_cart"] = (weighted_events["event"] == EVENT_CART).astype(int)
    weighted_events["_is_purchase"] = (weighted_events["event"] == EVENT_PURCHASE).astype(int)

    user_agg = (
        weighted_events.groupby("user_id", as_index=False)
        .agg(
            total_interactions=("item_id", "count"),
            unique_products_interacted=("item_id", "nunique"),
            total_views=("_is_view", "sum"),
            total_carts=("_is_cart", "sum"),
            total_purchases=("_is_purchase", "sum"),
            average_interaction_strength=("event_weight", "mean"),
        )
    )

    # Left join keeps cold-start users who have zero training interactions
    merged = base.merge(user_agg, on="user_id", how="left")

    int_cols = (
        "total_interactions",
        "unique_products_interacted",
        "total_views",
        "total_carts",
        "total_purchases",
    )
    for col in int_cols:
        merged[col] = merged[col].fillna(0).astype(int)

    merged["average_interaction_strength"] = (
        merged["average_interaction_strength"].fillna(0.0).round(4).astype(float)
    )

    return merged[list(USER_FEATURE_COLUMNS)].reset_index(drop=True)
