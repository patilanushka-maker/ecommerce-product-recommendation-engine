"""Unit tests for implicit feedback conversion and user-product aggregation."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.features.implicit_feedback import (
    add_implicit_feedback_weights,
    aggregate_user_item_interactions,
)


def _sample_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U2", "U2"],
            "item_id": ["I1", "I1", "I1", "I1", "I2"],
            "event": ["view", "cart", "purchase", "view", "cart"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-01T10:10:00Z",
                "2025-01-02T12:00:00Z",
                "2025-01-03T14:00:00Z",
            ],
        }
    )


def test_add_implicit_feedback_weights_preserves_original_data() -> None:
    """Weights should be 1, 3, 5 while preserving the original DataFrame untouched."""
    raw = _sample_events()
    raw_copy = raw.copy()

    weighted = add_implicit_feedback_weights(raw)

    # Original DataFrame must remain unmodified
    pd.testing.assert_frame_equal(raw, raw_copy)
    assert "event_weight" not in raw.columns
    assert "event" in weighted.columns
    assert weighted["event_weight"].tolist() == [1.0, 3.0, 5.0, 1.0, 3.0]


def test_unsupported_event_type_raises_value_error() -> None:
    """Unsupported event types must raise a clear ValueError."""
    bad = _sample_events()
    bad.loc[1, "event"] = "wishlist"

    with pytest.raises(ValueError, match="Unsupported event types"):
        add_implicit_feedback_weights(bad)


def test_empty_dataframe_raises_value_error() -> None:
    """Empty interaction DataFrame should raise ValueError."""
    empty = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
    with pytest.raises(ValueError, match="empty"):
        add_implicit_feedback_weights(empty)


def test_aggregate_user_item_interactions_strength_and_count() -> None:
    """View (1) + Cart (3) + Purchase (5) for (U1, I1) must aggregate to strength=9, count=3."""
    events = _sample_events()
    agg = aggregate_user_item_interactions(events)

    assert len(agg) == 3
    u1_i1 = agg[(agg["user_id"] == "U1") & (agg["item_id"] == "I1")].iloc[0]
    assert u1_i1["interaction_strength"] == pytest.approx(9.0)
    assert u1_i1["interaction_count"] == 3
    assert u1_i1["last_ts"] == "2025-01-01T10:10:00Z"

    u2_i1 = agg[(agg["user_id"] == "U2") & (agg["item_id"] == "I1")].iloc[0]
    assert u2_i1["interaction_strength"] == pytest.approx(1.0)
    assert u2_i1["interaction_count"] == 1

    u2_i2 = agg[(agg["user_id"] == "U2") & (agg["item_id"] == "I2")].iloc[0]
    assert u2_i2["interaction_strength"] == pytest.approx(3.0)
    assert u2_i2["interaction_count"] == 1
