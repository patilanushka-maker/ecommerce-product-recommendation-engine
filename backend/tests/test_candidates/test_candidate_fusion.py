"""Unit tests for rank-based hybrid candidate fusion."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.candidates.candidate_fusion import (
    HYBRID_CANDIDATE_COLUMNS,
    SOURCE_CONTENT,
    SOURCE_COOCCURRENCE,
    SOURCE_FAISS,
    SOURCE_POPULARITY,
    fuse_candidates,
)


def _df(items_scores: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(items_scores, columns=["item_id", "candidate_score"])


def test_rank_normalization_weighted_fusion_dedup_and_source_tracking() -> None:
    """Rank scores (1/rank), weighted sum, duplicate merging, and source labels must be exact."""
    source_candidates = {
        # Duplicate I1 in cooccurrence should only count once at its best rank (rank 1 -> 1.0)
        SOURCE_COOCCURRENCE: _df([("I1", 10.0), ("I1", 2.0), ("I2", 5.0)]),
        # Content: I2 rank 1 (1.0), I1 rank 2 (0.5)
        SOURCE_CONTENT: _df([("I2", 0.9), ("I1", 0.6)]),
        # FAISS: empty
        SOURCE_FAISS: _df([]),
        # Popularity: I3 rank 1 (1.0), I1 rank 2 (0.5)
        SOURCE_POPULARITY: _df([("I3", 100.0), ("I1", 80.0)]),
    }
    weights = {
        SOURCE_COOCCURRENCE: 0.30,
        SOURCE_CONTENT: 0.30,
        SOURCE_FAISS: 0.20,
        SOURCE_POPULARITY: 0.20,
    }

    fused = fuse_candidates("U1", source_candidates, weights=weights, max_candidates=10)

    assert tuple(fused.columns) == HYBRID_CANDIDATE_COLUMNS
    assert fused["item_id"].is_unique

    # Expected scores:
    # I1: 0.30*1.0 + 0.30*0.5 + 0.20*0.0 + 0.20*0.5 = 0.55 (cooccurrence,content,popularity)
    # I2: 0.30*0.5 + 0.30*1.0 + 0.20*0.0 + 0.20*0.0 = 0.45 (cooccurrence,content)
    # I3: 0.30*0.0 + 0.30*0.0 + 0.20*0.0 + 0.20*1.0 = 0.20 (popularity)
    assert fused["item_id"].tolist() == ["I1", "I2", "I3"]
    assert fused["hybrid_score"].tolist() == [
        pytest.approx(0.55),
        pytest.approx(0.45),
        pytest.approx(0.20),
    ]
    assert fused["recommendation_sources"].tolist() == [
        "cooccurrence,content,popularity",
        "cooccurrence,content",
        "popularity",
    ]
    assert fused.loc[0, "cooccurrence_rank_score"] == pytest.approx(1.0)
    assert fused.loc[0, "content_rank_score"] == pytest.approx(0.5)
    assert fused.loc[0, "faiss_rank_score"] == pytest.approx(0.0)
    assert fused.loc[0, "popularity_rank_score"] == pytest.approx(0.5)


def test_deterministic_tie_breaking_by_item_id() -> None:
    """Identical hybrid scores must break ties deterministically by ascending item_id."""
    sources = {
        SOURCE_COOCCURRENCE: _df([("I02", 5.0)]),
        SOURCE_CONTENT: _df([("I01", 5.0)]),
    }
    weights = {
        SOURCE_COOCCURRENCE: 0.5,
        SOURCE_CONTENT: 0.5,
        SOURCE_FAISS: 0.0,
        SOURCE_POPULARITY: 0.0,
    }
    fused = fuse_candidates("U1", sources, weights=weights, max_candidates=5)
    assert fused["item_id"].tolist() == ["I01", "I02"]


def test_all_empty_sources_returns_empty_schema() -> None:
    """When all candidate sources are empty or None, return an empty DataFrame cleanly."""
    fused = fuse_candidates(
        "U1",
        {
            SOURCE_COOCCURRENCE: None,
            SOURCE_CONTENT: _df([]),
            SOURCE_FAISS: None,
            SOURCE_POPULARITY: _df([]),
        },
        max_candidates=10,
    )
    assert fused.empty
    assert tuple(fused.columns) == HYBRID_CANDIDATE_COLUMNS


@pytest.mark.parametrize(
    "bad_weights",
    [
        {SOURCE_COOCCURRENCE: -0.1, SOURCE_CONTENT: 0.5, SOURCE_FAISS: 0.3, SOURCE_POPULARITY: 0.3},
        {SOURCE_COOCCURRENCE: 0.0, SOURCE_CONTENT: 0.0, SOURCE_FAISS: 0.0, SOURCE_POPULARITY: 0.0},
        {"unknown_source": 1.0},
    ],
)
def test_invalid_weights_raise_value_error(bad_weights: dict[str, float]) -> None:
    """Negative, all-zero, or unknown source weights must raise ValueError."""
    with pytest.raises(ValueError):
        fuse_candidates("U1", {SOURCE_POPULARITY: _df([("I1", 1.0)])}, weights=bad_weights)
