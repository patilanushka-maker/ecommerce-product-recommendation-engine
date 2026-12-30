"""Unit tests for TF-IDF content-based candidate generation."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.candidates.content_candidate_generator import (
    CONTENT_CANDIDATE_COLUMNS,
    generate_content_candidates,
)


def _manual_interactions_and_content_sim() -> tuple[pd.DataFrame, pd.DataFrame]:
    interactions = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2"],
            "item_id": ["I1", "I2", "I9"],
            "interaction_strength": [5.0, 2.0, 3.0],
        }
    )
    content_sim = pd.DataFrame(
        {
            "item_id": ["I1", "I1", "I1", "I2", "I2"],
            "related_item_id": ["I2", "I3", "I4", "I3", "I5"],
            "similarity_score": [0.9, 0.6, 0.6, 0.5, 0.4],
        }
    )
    return interactions, content_sim


def test_content_candidate_scoring_exclusion_dedup_and_sorting() -> None:
    """Weighted candidate scores should exclude seen items, deduplicate, and sort deterministically."""
    interactions, content_sim = _manual_interactions_and_content_sim()

    # U1 saw I1 (5.0) and I2 (2.0)
    # I3: 5.0 * 0.6 + 2.0 * 0.5 = 4.0
    # I4: 5.0 * 0.6 = 3.0
    # I5: 2.0 * 0.4 = 0.8
    # Seen item I2 must be excluded!
    candidates = generate_content_candidates(
        "U1", interactions, content_sim, max_candidates=10
    )

    assert tuple(candidates.columns) == CONTENT_CANDIDATE_COLUMNS
    assert candidates["item_id"].is_unique
    assert "I1" not in set(candidates["item_id"])
    assert "I2" not in set(candidates["item_id"])

    assert candidates["item_id"].tolist() == ["I3", "I4", "I5"]
    assert candidates["candidate_score"].tolist() == [
        pytest.approx(4.0),
        pytest.approx(3.0),
        pytest.approx(0.8),
    ]


def test_content_candidates_respect_max_and_tie_break() -> None:
    """Tied candidate scores must sort by ascending item_id and cap at max_candidates."""
    interactions = pd.DataFrame(
        {"user_id": ["U1"], "item_id": ["I1"], "interaction_strength": [1.0]}
    )
    content_sim = pd.DataFrame(
        {
            "item_id": ["I1", "I1", "I1"],
            "related_item_id": ["I03", "I01", "I02"],
            "similarity_score": [0.7, 0.7, 0.7],
        }
    )

    candidates = generate_content_candidates("U1", interactions, content_sim, max_candidates=2)
    assert candidates["item_id"].tolist() == ["I01", "I02"]


def test_unknown_user_empty_history_and_no_text_neighbors() -> None:
    """Unknown users, empty histories, and products with no content neighbors return empty DataFrames."""
    interactions, content_sim = _manual_interactions_and_content_sim()

    unknown = generate_content_candidates("U999", interactions, content_sim, max_candidates=5)
    assert unknown.empty
    assert tuple(unknown.columns) == CONTENT_CANDIDATE_COLUMNS

    # U2 interacted only with I9 which has no content neighbors (e.g., empty text product)
    no_text = generate_content_candidates("U2", interactions, content_sim, max_candidates=5)
    assert no_text.empty

    empty_inter = pd.DataFrame(columns=["user_id", "item_id", "interaction_strength"])
    empty_res = generate_content_candidates("U1", empty_inter, content_sim, max_candidates=5)
    assert empty_res.empty
