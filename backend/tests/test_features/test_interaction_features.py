"""Unit tests for user-product interaction feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.features.interaction_features import (
    INTERACTION_FEATURE_COLUMNS,
    build_interaction_features,
)


def test_build_interaction_features_counts_strength_and_timestamp() -> None:
    """Per-pair counts, total strength, and last timestamp should match manual values."""
    train_events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U2"],
            "item_id": ["I1", "I1", "I1", "I2"],
            "event": ["view", "cart", "purchase", "view"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-01T10:15:00Z",
                "2025-01-02T09:00:00Z",
            ],
        }
    )
    raw_copy = train_events.copy()

    features = build_interaction_features(train_events)

    pd.testing.assert_frame_equal(train_events, raw_copy)
    assert tuple(features.columns) == INTERACTION_FEATURE_COLUMNS
    assert len(features) == 2

    u1_i1 = features[(features["user_id"] == "U1") & (features["item_id"] == "I1")].iloc[0]
    assert u1_i1["interaction_count"] == 3
    assert u1_i1["interaction_strength"] == pytest.approx(9.0)
    assert u1_i1["view_count"] == 1
    assert u1_i1["cart_count"] == 1
    assert u1_i1["purchase_count"] == 1
    assert u1_i1["last_interaction_timestamp"] == "2025-01-01T10:15:00Z"


def test_build_interaction_features_empty_raises() -> None:
    """Empty training events DataFrame must raise ValueError."""
    empty = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
    with pytest.raises(ValueError, match="empty"):
        build_interaction_features(empty)
