"""Implicit feedback conversion and user-product interaction aggregation.

In e-commerce, users rarely rate every product explicitly. Instead, their
actions give us *implicit feedback*:
- view     -> weight 1 (light browsing interest)
- cart     -> weight 3 (strong purchase intent)
- purchase -> weight 5 (confirmed preference)

Example:
    If user U0001 views item I0010 (1), adds it to cart (3), and purchases it (5),
    the total interaction strength for (U0001, I0010) is 1 + 3 + 5 = 9,
    with an interaction count of 3.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from recommender.config.constants import DEFAULT_EVENT_WEIGHTS


def add_implicit_feedback_weights(
    events_df: pd.DataFrame,
    event_weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``events_df`` with a numeric ``event_weight`` column.

    The original ``events_df`` is never modified in place, and the original
    ``event`` column is preserved.

    Args:
        events_df: DataFrame containing at least an ``event`` column.
        event_weights: Optional mapping from event name to numeric weight.
            Defaults to ``{"view": 1.0, "cart": 3.0, "purchase": 5.0}``.

    Raises:
        ValueError: If ``event`` column is missing, DataFrame is empty,
            or any unsupported event type is present.
    """
    if "event" not in events_df.columns:
        raise ValueError("events_df must contain an 'event' column.")
    if events_df.empty:
        raise ValueError("events_df is empty; cannot compute implicit feedback weights.")

    weights = dict(event_weights) if event_weights is not None else dict(DEFAULT_EVENT_WEIGHTS)
    if not weights:
        raise ValueError("event_weights mapping must not be empty.")

    unsupported_mask = ~events_df["event"].isin(weights.keys())
    if unsupported_mask.any():
        bad_values = sorted(
            events_df.loc[unsupported_mask, "event"].dropna().astype(str).unique().tolist()
        )
        missing_count = int(events_df["event"].isna().sum())
        raise ValueError(
            f"Unsupported event types found: {bad_values} (missing={missing_count}). "
            f"Supported types: {sorted(weights.keys())}."
        )

    weighted_df = events_df.copy()
    weighted_df["event_weight"] = weighted_df["event"].map(weights).astype(float)
    return weighted_df


def aggregate_user_item_interactions(
    events_df: pd.DataFrame,
    event_weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Aggregate weighted interactions for each ``(user_id, item_id)`` pair.

    Calculates:
    - ``interaction_strength``: Sum of ``event_weight`` for the pair.
    - ``interaction_count``: Total number of events for the pair.
    - ``last_ts``: Most recent event timestamp for the pair (if ``ts`` exists).

    Args:
        events_df: Event DataFrame containing ``user_id``, ``item_id``, and ``event``.
        event_weights: Optional custom event weight mapping.

    Returns:
        DataFrame with one row per unique ``(user_id, item_id)`` pair.
    """
    required = {"user_id", "item_id", "event"}
    missing = sorted(required - set(events_df.columns))
    if missing:
        raise ValueError(f"events_df is missing required columns: {missing}.")

    weighted_df = add_implicit_feedback_weights(events_df, event_weights=event_weights)

    agg_spec: dict[str, tuple[str, str]] = {
        "interaction_strength": ("event_weight", "sum"),
        "interaction_count": ("event_weight", "count"),
    }
    if "ts" in weighted_df.columns:
        agg_spec["last_ts"] = ("ts", "max")

    aggregated = (
        weighted_df.groupby(["user_id", "item_id"], as_index=False)
        .agg(**agg_spec)
        .sort_values(["user_id", "item_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    aggregated["interaction_strength"] = aggregated["interaction_strength"].astype(float)
    aggregated["interaction_count"] = aggregated["interaction_count"].astype(int)
    return aggregated
