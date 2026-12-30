"""Graded relevance label generation from a future interaction window.

Relevance scale (strongest future event per user-item pair):
    0 -> no future interaction
    1 -> future view
    2 -> future cart (without purchase)
    3 -> future purchase

Future interactions are used *exclusively* for labels and must never enter
ranking features.
"""

from __future__ import annotations

import pandas as pd

EVENT_TO_RELEVANCE: dict[str, int] = {
    "view": 1,
    "cart": 2,
    "purchase": 3,
}

VALID_RELEVANCE_LABELS: tuple[int, ...] = (0, 1, 2, 3)


def assign_relevance_labels(
    candidates_df: pd.DataFrame,
    future_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach graded ``relevance_label`` (0–3) to candidate rows from future events.

    Only rows present in ``candidates_df`` appear in the output. Candidates with
    no matching future interaction receive ``relevance_label = 0``.

    Args:
        candidates_df: Candidate DataFrame containing ``user_id`` and ``item_id``.
        future_events_df: Future label-window events containing ``user_id``,
            ``item_id``, and ``event``.

    Returns:
        Copy of ``candidates_df`` with integer column ``relevance_label``.
    """
    required_cands = {"user_id", "item_id"}
    missing_cands = sorted(required_cands - set(candidates_df.columns))
    if missing_cands:
        raise ValueError(f"candidates_df is missing required columns: {missing_cands}.")

    result = candidates_df.copy()
    if result.empty:
        result["relevance_label"] = pd.Series(dtype="int64")
        return result

    if future_events_df is None or future_events_df.empty:
        result["relevance_label"] = 0
        return result

    required_events = {"user_id", "item_id", "event"}
    missing_events = sorted(required_events - set(future_events_df.columns))
    if missing_events:
        raise ValueError(f"future_events_df is missing required columns: {missing_events}.")

    future = future_events_df[["user_id", "item_id", "event"]].copy()
    future["user_id"] = future["user_id"].astype(str)
    future["item_id"] = future["item_id"].astype(str)

    invalid_mask = ~future["event"].isin(EVENT_TO_RELEVANCE.keys())
    if invalid_mask.any():
        bad = sorted(future.loc[invalid_mask, "event"].dropna().astype(str).unique().tolist())
        raise ValueError(
            f"Unsupported event types in future_events_df: {bad}. "
            f"Allowed: {sorted(EVENT_TO_RELEVANCE.keys())}."
        )

    future["_grade"] = future["event"].map(EVENT_TO_RELEVANCE).astype(int)

    # Strongest event observed per (user_id, item_id) in the future window
    strongest = (
        future.groupby(["user_id", "item_id"], as_index=False)["_grade"]
        .max()
        .rename(columns={"_grade": "relevance_label"})
    )

    result["user_id"] = result["user_id"].astype(str)
    result["item_id"] = result["item_id"].astype(str)
    if "relevance_label" in result.columns:
        result = result.drop(columns=["relevance_label"])

    labeled = result.merge(strongest, on=["user_id", "item_id"], how="left")
    labeled["relevance_label"] = labeled["relevance_label"].fillna(0).astype(int)
    return labeled
