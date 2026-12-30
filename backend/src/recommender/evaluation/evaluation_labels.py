"""Test-period ground-truth relevance label construction for offline evaluation.

Relevance conventions (consistent with Phase 11 ``ranking/labels.py``):
    - Implicit feedback weights (Phase 4): view = 1, cart = 3, purchase = 5.
    - Graded relevance (strongest test-period event per user-item pair):
        0 = no test interaction
        1 = view
        2 = cart (without purchase)
        3 = purchase
    - Binary relevance:
        0 = no test interaction
        1 = at least one test interaction (view, cart, or purchase)

Repeated test-period interactions for the same ``(user_id, item_id)`` pair are
collapsed into a single ground-truth row using the strongest observed event.
"""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

from recommender.config.constants import DEFAULT_EVENT_WEIGHTS
from recommender.ranking.labels import EVENT_TO_RELEVANCE

EVALUATION_LABEL_COLUMNS: tuple[str, ...] = (
    "user_id",
    "item_id",
    "binary_relevance",
    "graded_relevance",
    "event_count",
    "total_event_weight",
)


def build_test_relevance_labels(
    test_events_df: pd.DataFrame,
    *,
    valid_item_ids: Collection[str] | None = None,
    historical_cutoff_ts: str | pd.Timestamp | None = None,
    seen_user_item_pairs: Collection[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Build deduplicated binary and graded relevance labels from test events.

    For unseen-item recommendation evaluation, pass ``seen_user_item_pairs``
    from historical training data so previously seen ``(user_id, item_id)``
    pairs are excluded from eligible ground-truth labels without modifying
    ``test_events_df``.

    Args:
        test_events_df: Held-out test-period event log containing ``user_id``,
            ``item_id``, ``event``, and ``ts``.
        valid_item_ids: Optional set of valid catalogue item IDs; test events
            for unknown items are excluded if supplied.
        historical_cutoff_ts: Optional maximum historical timestamp. When set,
            raises ``ValueError`` if any test event has ``ts <= historical_cutoff_ts``.
        seen_user_item_pairs: Optional collection of ``(user_id, item_id)``
            pairs observed in historical training data before the cutoff. When
            provided, those pairs are excluded from eligible ground-truth labels.

    Returns:
        DataFrame with one row per eligible unique ``(user_id, item_id)`` pair
        in the test period and columns ``EVALUATION_LABEL_COLUMNS``.
    """
    required_cols = {"user_id", "item_id", "event", "ts"}
    missing = sorted(required_cols - set(test_events_df.columns))
    if missing:
        raise ValueError(f"test_events_df is missing required columns: {missing}.")

    if test_events_df.empty:
        return pd.DataFrame(
            {
                "user_id": pd.Series(dtype="string"),
                "item_id": pd.Series(dtype="string"),
                "binary_relevance": pd.Series(dtype="int64"),
                "graded_relevance": pd.Series(dtype="int64"),
                "event_count": pd.Series(dtype="int64"),
                "total_event_weight": pd.Series(dtype="float64"),
            }
        )

    df = test_events_df[["user_id", "item_id", "event", "ts"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)

    # Validate event types strictly
    invalid_mask = ~df["event"].isin(EVENT_TO_RELEVANCE.keys())
    if invalid_mask.any():
        bad = sorted(df.loc[invalid_mask, "event"].dropna().astype(str).unique().tolist())
        raise ValueError(
            f"Unsupported event types in test_events_df: {bad}. "
            f"Allowed: {sorted(EVENT_TO_RELEVANCE.keys())}."
        )

    # Enforce strict chronological boundary against historical cutoff
    if historical_cutoff_ts is not None:
        cutoff_dt = pd.to_datetime(historical_cutoff_ts, utc=True)
        test_ts = pd.to_datetime(df["ts"], utc=True)
        if test_ts.isna().any():
            raise ValueError("test_events_df contains unparseable timestamps.")
        if (test_ts <= cutoff_dt).any():
            raise ValueError(
                "Temporal leakage detected: test_events_df contains events at or "
                f"before historical cutoff {cutoff_dt.isoformat()}."
            )

    if valid_item_ids is not None:
        valid_set = {str(item_id) for item_id in valid_item_ids}
        df = df.loc[df["item_id"].isin(valid_set)].copy()
        if df.empty:
            return build_test_relevance_labels(
                df.iloc[0:0], valid_item_ids=None, historical_cutoff_ts=None
            )

    if seen_user_item_pairs is not None:
        seen_set = {(str(u), str(i)) for u, i in seen_user_item_pairs}
        if seen_set:
            keep_mask = [
                (u, i) not in seen_set
                for u, i in zip(df["user_id"], df["item_id"])
            ]
            df = df.loc[keep_mask].copy()
            if df.empty:
                return build_test_relevance_labels(
                    df.iloc[0:0], valid_item_ids=None, historical_cutoff_ts=None
                )

    df["_grade"] = df["event"].map(EVENT_TO_RELEVANCE).astype("int64")
    df["_weight"] = df["event"].map(DEFAULT_EVENT_WEIGHTS).astype("float64")

    aggregated = (
        df.groupby(["user_id", "item_id"], as_index=False)
        .agg(
            graded_relevance=("_grade", "max"),
            event_count=("event", "size"),
            total_event_weight=("_weight", "sum"),
        )
        .sort_values(by=["user_id", "item_id"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    aggregated["binary_relevance"] = 1
    aggregated["binary_relevance"] = aggregated["binary_relevance"].astype("int64")
    aggregated["graded_relevance"] = aggregated["graded_relevance"].astype("int64")
    aggregated["event_count"] = aggregated["event_count"].astype("int64")
    aggregated["total_event_weight"] = aggregated["total_event_weight"].astype("float64")
    return aggregated[list(EVALUATION_LABEL_COLUMNS)]


def build_user_ground_truth_maps(
    labels_df: pd.DataFrame,
) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    """Convert aggregated test labels into per-user binary and graded lookup maps.

    Args:
        labels_df: Output of ``build_test_relevance_labels``.

    Returns:
        Tuple ``(binary_by_user, graded_by_user)`` where:
        - ``binary_by_user[user_id]`` is the set of relevant ``item_id``s.
        - ``graded_by_user[user_id]`` maps ``item_id`` -> integer grade (1, 2, or 3).
    """
    required = {"user_id", "item_id", "binary_relevance", "graded_relevance"}
    missing = sorted(required - set(labels_df.columns))
    if missing:
        raise ValueError(f"labels_df is missing required columns: {missing}.")

    binary_by_user: dict[str, set[str]] = {}
    graded_by_user: dict[str, dict[str, int]] = {}

    for row in labels_df.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        grade = int(row.graded_relevance)
        if int(row.binary_relevance) > 0 and grade > 0:
            binary_by_user.setdefault(uid, set()).add(iid)
            graded_by_user.setdefault(uid, {})[iid] = grade

    return binary_by_user, graded_by_user
