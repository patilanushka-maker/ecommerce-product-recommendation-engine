"""Unit tests for leakage-safe ranking feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.ranking.ranking_features import (
    IDENTIFIER_COLUMNS,
    RANKING_FEATURE_COLUMNS,
    build_ranking_features,
)


def _manual_ranking_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3"],
            "category": ["Electronics", "Electronics", "Books"],
            "price": [100.0, 150.0, 20.0],
        }
    )
    history_events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2"],
            "item_id": ["I1", "I1", "I2"],
            "event": ["view", "purchase", "cart"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-02T10:00:00Z",
            ],
        }
    )
    candidates = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["I2", "I3"],
            "cooccurrence_rank_score": [1.0, 0.0],
            "content_rank_score": [0.5, 1.0],
            "faiss_rank_score": [1.0, 0.0],
            "popularity_rank_score": [1.0, 0.5],
            "hybrid_score": [0.85, 0.40],
            "recommendation_sources": [
                "cooccurrence,content,faiss,popularity",
                "content,popularity",
            ],
        }
    )
    return candidates, history_events, items


def test_build_ranking_features_user_item_category_and_candidate_signals() -> None:
    """All 28 historical, category-preference, and candidate-source features must be exact."""
    candidates, history_events, items = _manual_ranking_inputs()
    feats = build_ranking_features(candidates, history_events, items)

    assert list(feats.columns) == list(IDENTIFIER_COLUMNS) + list(RANKING_FEATURE_COLUMNS)
    assert len(feats) == 2

    row_i2 = feats.loc[feats["item_id"] == "I2"].iloc[0]
    row_i3 = feats.loc[feats["item_id"] == "I3"].iloc[0]

    # User U1 history: 1 view (1) + 1 purchase (5) on I1 (Electronics)
    assert row_i2["user_total_interactions"] == 2
    assert row_i2["user_total_views"] == 1
    assert row_i2["user_total_purchases"] == 1
    assert row_i2["user_unique_products"] == 1
    assert row_i2["user_avg_interaction_strength"] == pytest.approx(3.0)

    # Product I2 history: 1 cart from U2 -> popularity_score = 3.0
    assert row_i2["item_price"] == pytest.approx(150.0)
    assert row_i2["item_cart_count"] == 1
    assert row_i2["item_popularity_score"] == pytest.approx(3.0)

    # Unseen candidate -> user-product history is all 0
    assert row_i2["up_previously_interacted"] == 0
    assert row_i2["up_prev_interaction_count"] == 0

    # Candidate-source features
    assert row_i2["num_contributing_sources"] == 4
    assert row_i3["num_contributing_sources"] == 2

    # Category preferences: U1 interacted twice (1 purchase) in Electronics -> top category!
    assert row_i2["user_category_interaction_count"] == 2
    assert row_i2["user_category_purchase_count"] == 1
    assert row_i2["is_user_top_category"] == 1

    # Books (I3) has 0 historical interactions for U1 -> not top category
    assert row_i3["user_category_interaction_count"] == 0
    assert row_i3["user_category_purchase_count"] == 0
    assert row_i3["is_user_top_category"] == 0
