"""Unit tests for product (item) feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.features.item_features import ITEM_FEATURE_COLUMNS, build_item_features


def _manual_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3"],
            "title": ["Headphones", "Sneakers", "Yoga Mat"],
            "category": ["Electronics", "Fashion", "Sports"],
            "brand": ["Voltix", "Veloce", "ApexFit"],
            "price": [99.99, 59.50, 29.00],
            "desc_text": ["Desc 1", "Desc 2", "Desc 3"],
            "tags": ["audio wireless", "shoes casual", "fitness mat"],
        }
    )


def _manual_train_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2"],
            "item_id": ["I1", "I1", "I1"],
            "event": ["view", "purchase", "cart"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:10:00Z",
                "2025-01-02T12:00:00Z",
            ],
        }
    )


def test_build_item_features_calculations_and_cold_start() -> None:
    """Active item counts/averages and cold-start item zeros should be exact."""
    items = _manual_items()
    events = _manual_train_events()
    items_copy = items.copy()

    result = build_item_features(items, events)

    pd.testing.assert_frame_equal(items, items_copy)
    assert tuple(result.columns) == ITEM_FEATURE_COLUMNS
    assert len(result) == 3  # Cold-start items I2, I3 preserved

    indexed = result.set_index("item_id")
    assert indexed.loc["I1", "title"] == "Headphones"
    assert indexed.loc["I1", "price"] == pytest.approx(99.99)
    assert indexed.loc["I1", "total_interactions"] == 3
    assert indexed.loc["I1", "unique_users"] == 2
    assert indexed.loc["I1", "total_views"] == 1
    assert indexed.loc["I1", "total_carts"] == 1
    assert indexed.loc["I1", "total_purchases"] == 1
    assert indexed.loc["I1", "average_interaction_strength"] == pytest.approx(3.0)

    # Cold-start product I3 has zero interaction counts
    assert indexed.loc["I3", "total_interactions"] == 0
    assert indexed.loc["I3", "unique_users"] == 0
    assert indexed.loc["I3", "average_interaction_strength"] == pytest.approx(0.0)


def test_build_item_features_empty_items_raises() -> None:
    """Empty item catalog must raise ValueError."""
    empty_items = pd.DataFrame(
        columns=["item_id", "title", "category", "brand", "price", "desc_text", "tags"]
    )
    with pytest.raises(ValueError, match="empty"):
        build_item_features(empty_items, _manual_train_events())
