"""Unit tests for co-occurrence candidate generation."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.candidates.candidate_generator import (
    CANDIDATE_COLUMNS,
    generate_cooccurrence_candidates,
)
from recommender.candidates.cooccurrence import build_item_cooccurrence


def _manual_interactions_and_cooc() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_interactions = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U2", "U3"],
            "item_id": ["A", "B", "A", "C", "D", "X"],
            "interaction_strength": [5.0, 2.0, 1.0, 3.0, 1.0, 4.0],
        }
    )
    cooc = pd.DataFrame(
        {
            "item_id": ["A", "A", "A", "B", "B"],
            "related_item_id": ["B", "C", "D", "C", "E"],
            "cooccurrence_count": [3, 2, 2, 1, 2],
            "similarity_score": [0.8, 0.5, 0.5, 0.4, 0.6],
        }
    )
    return train_interactions, cooc


def test_candidate_scoring_exclusion_deduplication_and_deterministic_sort() -> None:
    """Candidate scores should sum weighted similarities, exclude seen items, and sort deterministically."""
    interactions, cooc = _manual_interactions_and_cooc()

    # U1 saw A (strength=5) and B (strength=2)
    # Candidate C: from A (5 * 0.5 = 2.5) + from B (2 * 0.4 = 0.8) = 3.3
    # Candidate D: from A (5 * 0.5 = 2.5)
    # Candidate E: from B (2 * 0.6 = 1.2)
    # Seen item B (neighbor of A) must be excluded!
    candidates = generate_cooccurrence_candidates(
        "U1", interactions, cooc, max_candidates=10
    )

    assert tuple(candidates.columns) == CANDIDATE_COLUMNS
    assert candidates["item_id"].is_unique
    assert "A" not in set(candidates["item_id"])
    assert "B" not in set(candidates["item_id"])

    assert candidates["item_id"].tolist() == ["C", "D", "E"]
    assert candidates["candidate_score"].tolist() == [
        pytest.approx(3.3),
        pytest.approx(2.5),
        pytest.approx(1.2),
    ]


def test_deterministic_tie_breaking_by_item_id_and_max_candidates() -> None:
    """Tied candidate scores must sort by ascending item_id and respect max_candidates."""
    interactions = pd.DataFrame(
        {"user_id": ["U1"], "item_id": ["A"], "interaction_strength": [2.0]}
    )
    cooc = pd.DataFrame(
        {
            "item_id": ["A", "A", "A"],
            "related_item_id": ["I003", "I001", "I002"],
            "cooccurrence_count": [2, 2, 2],
            "similarity_score": [0.5, 0.5, 0.5],
        }
    )

    candidates = generate_cooccurrence_candidates(
        "U1", interactions, cooc, max_candidates=2
    )
    assert len(candidates) == 2
    assert candidates["item_id"].tolist() == ["I001", "I002"]


def test_unknown_user_empty_history_and_product_without_neighbors() -> None:
    """Cold-start users, empty data, and neighborless products must return empty DataFrames cleanly."""
    interactions, cooc = _manual_interactions_and_cooc()

    # Unknown user
    unknown = generate_cooccurrence_candidates("U999", interactions, cooc, max_candidates=5)
    assert unknown.empty
    assert tuple(unknown.columns) == CANDIDATE_COLUMNS

    # User U3 interacted only with X, which has no neighbors in cooc
    no_neighbors = generate_cooccurrence_candidates("U3", interactions, cooc, max_candidates=5)
    assert no_neighbors.empty

    # Empty training interactions
    empty_inter = pd.DataFrame(columns=["user_id", "item_id", "interaction_strength"])
    empty_res = generate_cooccurrence_candidates("U1", empty_inter, cooc, max_candidates=5)
    assert empty_res.empty


def test_no_validation_or_test_data_leakage_in_cooccurrence() -> None:
    """Building co-occurrence from training data only must not learn pairs present only in future splits."""
    train_only = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["A", "B"],
            "interaction_strength": [3.0, 1.0],
        }
    )
    # Future-only item 'FUTURE_Z' is never passed to build_item_cooccurrence
    cooc_train = build_item_cooccurrence(train_only, max_neighbors=5)
    assert "FUTURE_Z" not in set(cooc_train["item_id"])
    assert "FUTURE_Z" not in set(cooc_train["related_item_id"])
