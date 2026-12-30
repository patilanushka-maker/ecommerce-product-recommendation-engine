"""Unit tests for popularity-based fallback candidate generation."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.candidates.popularity import compute_product_popularity
from recommender.candidates.popularity_candidate_generator import (
    POPULARITY_CANDIDATE_COLUMNS,
    SOURCE_CATEGORY_POPULARITY,
    SOURCE_GLOBAL_POPULARITY,
    generate_popularity_candidates,
)


def _sample_popularity_and_interactions() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = pd.DataFrame(
        {
            "item_id": ["E1", "E2", "E3", "F1", "F2", "B1"],
            "category": ["Electronics", "Electronics", "Electronics", "Fashion", "Fashion", "Books"],
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["U1", "U2", "U2", "U3", "U3", "U4"],
            "item_id": ["E1", "E2", "F1", "F1", "F2", "B1"],
            # F1=10 (2 purchases), E2=5, E1=3, B1=3, F2=1, E3=0
            "event": ["cart", "purchase", "purchase", "purchase", "view", "cart"],
        }
    )
    pop = compute_product_popularity(items, events)

    train_interactions = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["E1", "F2"],
            # U1 has stronger Electronics history (5.0) than Fashion (1.0)
            "interaction_strength": [5.0, 1.0],
        }
    )
    return pop, train_interactions


def test_warm_user_uses_preferred_categories_excludes_seen_and_fills_global() -> None:
    """Warm user should get unseen Electronics first, then Fashion, then global fallback (Books)."""
    pop, interactions = _sample_popularity_and_interactions()

    res = generate_popularity_candidates("U1", pop, interactions, max_candidates=4)

    assert tuple(res.columns) == POPULARITY_CANDIDATE_COLUMNS
    assert len(res) == 4
    assert res["item_id"].is_unique
    # Seen items E1 and F2 must be excluded
    assert "E1" not in set(res["item_id"])
    assert "F2" not in set(res["item_id"])

    # Preferred Electronics unseen: E2 (score 5), E3 (score 0)
    # Next preferred Fashion unseen: F1 (score 10)
    # Remaining slot filled from global fallback: B1 (score 3)
    assert res["item_id"].tolist() == ["E2", "E3", "F1", "B1"]
    assert res["recommendation_source"].tolist() == [
        SOURCE_CATEGORY_POPULARITY,
        SOURCE_CATEGORY_POPULARITY,
        SOURCE_CATEGORY_POPULARITY,
        SOURCE_GLOBAL_POPULARITY,
    ]


def test_cold_start_and_unknown_users_get_global_popularity() -> None:
    """Cold-start and unknown users should receive global popularity without category assumptions."""
    pop, interactions = _sample_popularity_and_interactions()

    cold = generate_popularity_candidates("U_COLD", pop, interactions, max_candidates=3)
    unknown = generate_popularity_candidates("U_UNKNOWN", pop, None, max_candidates=3)

    pd.testing.assert_frame_equal(
        cold.drop(columns=["user_id"]),
        unknown.drop(columns=["user_id"]),
    )
    assert cold["item_id"].tolist() == ["F1", "E2", "B1"]
    assert (cold["recommendation_source"] == SOURCE_GLOBAL_POPULARITY).all()


def test_empty_catalogue_and_invalid_max_candidates() -> None:
    """Empty popularity table returns empty DataFrame; invalid max_candidates raises ValueError."""
    pop, interactions = _sample_popularity_and_interactions()
    empty_pop = pop.iloc[0:0]

    res = generate_popularity_candidates("U1", empty_pop, interactions, max_candidates=5)
    assert res.empty
    assert tuple(res.columns) == POPULARITY_CANDIDATE_COLUMNS

    with pytest.raises(ValueError, match="max_candidates"):
        generate_popularity_candidates("U1", pop, interactions, max_candidates=0)
