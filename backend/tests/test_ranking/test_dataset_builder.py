"""Unit tests for chronological ranking dataset construction and leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.ranking.dataset_builder import (
    build_ranking_dataset,
    split_events_two_way_chronological,
)


def _synthetic_history_and_future() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4"],
            "category": ["Electronics", "Electronics", "Fashion", "Books"],
            "price": [100.0, 120.0, 50.0, 25.0],
        }
    )
    history = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U2"],
            "item_id": ["I1", "I3", "I1", "I2", "I3"],
            "event": ["purchase", "view", "view", "purchase", "cart"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-02T10:00:00Z",
                "2025-01-03T10:00:00Z",
                "2025-01-04T10:00:00Z",
                "2025-01-05T10:00:00Z",
            ],
        }
    )
    future = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["I2", "I4"],
            "event": ["purchase", "view"],
            "ts": [
                "2025-01-10T10:00:00Z",
                "2025-01-11T10:00:00Z",
            ],
        }
    )
    return history, future, items


def test_build_ranking_dataset_chronological_and_excludes_future_from_features() -> None:
    """Features must reflect history only while labels reflect future events only."""
    history, future, items = _synthetic_history_and_future()
    ds = build_ranking_dataset(
        history,
        future,
        items,
        max_candidates_per_user=10,
        dataset_name="test_ranking",
    )

    assert not ds.empty
    assert ds["user_id"].unique().tolist() == ["U1"]
    # Seen items I1 and I3 must NOT be in U1's candidates
    assert "I1" not in set(ds["item_id"])
    assert "I3" not in set(ds["item_id"])
    assert (ds["up_previously_interacted"] == 0).all()

    # Future purchase on I2 gives label=3, future view on I4 gives label=1
    labels_by_item = dict(zip(ds["item_id"], ds["relevance_label"]))
    assert labels_by_item["I2"] == 3
    assert labels_by_item["I4"] == 1

    # Future events must NOT leak into U1's historical user_total_interactions (history had 2 events)
    assert (ds["user_total_interactions"] == 2).all()


def test_build_ranking_dataset_rejects_temporal_leakage() -> None:
    """History timestamps overlapping or after label timestamps must raise ValueError."""
    history, future, items = _synthetic_history_and_future()
    bad_future = future.copy()
    bad_future.loc[0, "ts"] = "2025-01-04T00:00:00Z"  # Before max(history.ts) = 2025-01-05

    with pytest.raises(ValueError, match="temporal leakage"):
        build_ranking_dataset(history, bad_future, items)


def test_two_way_chronological_split_keeps_identical_timestamps_together() -> None:
    """Internal train split must strictly separate history and label timestamps."""
    events = pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(6)],
            "item_id": [f"I{i}" for i in range(6)],
            "event": ["view"] * 6,
            "ts": [
                "2025-01-01T00:00:00Z",
                "2025-01-02T00:00:00Z",
                "2025-01-03T00:00:00Z",
                "2025-01-04T00:00:00Z",
                "2025-01-04T00:00:00Z",
                "2025-01-05T00:00:00Z",
            ],
        }
    )
    hist, lbl, _ = split_events_two_way_chronological(events, history_ratio=0.70)
    assert hist["ts"].max() < lbl["ts"].min()
    assert len(hist) + len(lbl) == 6
