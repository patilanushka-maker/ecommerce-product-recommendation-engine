"""Unit tests for interaction statistics computed on a single split."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.data.splitter import chronological_split
from recommender.features.implicit_feedback import aggregate_user_item_interactions
from recommender.features.interaction_stats import (
    average_interaction_strength,
    compute_interaction_statistics,
    event_distribution,
    interactions_per_product,
    interactions_per_user,
)


def _manual_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U2", "U2", "U3"],
            "item_id": ["I1", "I1", "I2", "I1", "I3", "I2"],
            "event": ["view", "purchase", "cart", "view", "view", "cart"],
            "ts": [
                "2025-01-01T00:00:00Z",
                "2025-01-02T00:00:00Z",
                "2025-01-03T00:00:00Z",
                "2025-01-04T00:00:00Z",
                "2025-01-05T00:00:00Z",
                "2025-01-06T00:00:00Z",
            ],
        }
    )


def test_user_and_product_interaction_counts() -> None:
    """Per-user and per-product counts and unique totals should match manual counts."""
    df = _manual_events()
    u_stats = interactions_per_user(df).set_index("user_id")
    p_stats = interactions_per_product(df).set_index("item_id")

    assert u_stats.loc["U1", "interaction_count"] == 3
    assert u_stats.loc["U1", "unique_products"] == 2
    assert u_stats.loc["U2", "interaction_count"] == 2
    assert u_stats.loc["U2", "unique_products"] == 2

    assert p_stats.loc["I1", "interaction_count"] == 3
    assert p_stats.loc["I1", "unique_users"] == 2
    assert p_stats.loc["I2", "interaction_count"] == 2
    assert p_stats.loc["I2", "unique_users"] == 2


def test_event_distribution_and_average_strength() -> None:
    """Event counts and average user-item interaction strength should be exact."""
    df = _manual_events()
    dist = event_distribution(df)
    assert dist == {"cart": 2, "purchase": 1, "view": 3}

    agg = aggregate_user_item_interactions(df)
    # Pairs: (U1,I1)=6, (U1,I2)=3, (U2,I1)=1, (U2,I3)=1, (U3,I2)=3 -> mean = 14/5 = 2.8
    assert average_interaction_strength(agg) == pytest.approx(2.8)

    stats = compute_interaction_statistics(df, agg)
    assert stats["total_events"] == 6
    assert stats["total_user_item_pairs"] == 5
    assert stats["unique_users"] == 3
    assert stats["unique_products"] == 3
    assert stats["average_interaction_strength"] == pytest.approx(2.8)


def test_training_only_stats_exclude_validation_and_test() -> None:
    """Statistics computed on train split must never reflect validation/test users or events."""
    df = pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(1, 11)],
            "item_id": [f"I{i}" for i in range(1, 11)],
            "event": ["view"] * 8 + ["purchase", "purchase"],
            "ts": [f"2025-01-{i:02d}T10:00:00Z" for i in range(1, 11)],
        }
    )
    split = chronological_split(df, train_ratio=0.70, validation_ratio=0.15, test_ratio=0.15)
    train_stats = compute_interaction_statistics(split.train)

    assert train_stats["total_events"] == len(split.train)
    assert "purchase" not in train_stats["event_distribution"]


def test_empty_inputs_raise_value_error() -> None:
    """Empty DataFrames should raise ValueError in stats functions."""
    empty = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
    with pytest.raises(ValueError, match="empty"):
        interactions_per_user(empty)
    with pytest.raises(ValueError, match="empty"):
        interactions_per_product(empty)
    with pytest.raises(ValueError, match="empty"):
        event_distribution(empty)
