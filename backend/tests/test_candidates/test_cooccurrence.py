"""Unit tests for item-item co-occurrence similarity calculations."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from recommender.candidates.cooccurrence import (
    COOCCURRENCE_COLUMNS,
    build_item_cooccurrence,
    load_item_cooccurrence,
    save_item_cooccurrence,
)


def _example_training_interactions() -> pd.DataFrame:
    """Manual example from the specification:
    U1 -> A, B, C; U2 -> A, B; U3 -> A, C.
    Includes a duplicate (U1, A) row to verify unique-per-user handling.
    """
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U1", "U2", "U2", "U3", "U3"],
            "item_id": ["A", "A", "B", "C", "A", "B", "A", "C"],
        }
    )


def test_cooccurrence_counts_similarity_and_no_self_similarity() -> None:
    """Counts and cosine-style similarity should match exact hand-calculated values."""
    df = _example_training_interactions()
    cooc = build_item_cooccurrence(df, max_neighbors=10)

    assert tuple(cooc.columns) == COOCCURRENCE_COLUMNS
    # No self-similarity
    assert (cooc["item_id"] != cooc["related_item_id"]).all()
    # All similarities strictly in [0, 1]
    assert ((cooc["similarity_score"] >= 0.0) & (cooc["similarity_score"] <= 1.0)).all()

    lookup = {
        (row.item_id, row.related_item_id): (row.cooccurrence_count, row.similarity_score)
        for row in cooc.itertuples()
    }

    # users(A)=3, users(B)=2, users(C)=2 (duplicate U1-A ignored!)
    expected_ab = round(2 / math.sqrt(3 * 2), 6)
    expected_ac = round(2 / math.sqrt(3 * 2), 6)
    expected_bc = round(1 / math.sqrt(2 * 2), 6)

    assert lookup[("A", "B")] == (2, pytest.approx(expected_ab))
    assert lookup[("A", "C")] == (2, pytest.approx(expected_ac))
    assert lookup[("B", "C")] == (1, pytest.approx(expected_bc))
    assert lookup[("B", "A")] == (2, pytest.approx(expected_ab))


def test_top_neighbor_limit_keeps_highest_similarity_deterministically() -> None:
    """max_neighbors=1 should keep only the top neighbor per product."""
    df = _example_training_interactions()
    cooc = build_item_cooccurrence(df, max_neighbors=1)

    counts_per_item = cooc.groupby("item_id").size()
    assert (counts_per_item <= 1).all()

    # For A, B and C tie on similarity (0.816497) and count (2) -> deterministic tie-break picks B
    a_neighbor = cooc.loc[cooc["item_id"] == "A", "related_item_id"].iloc[0]
    assert a_neighbor == "B"


def test_empty_training_dataset_returns_empty_schema() -> None:
    """Empty training interactions should return an empty DataFrame with expected columns."""
    empty = pd.DataFrame(columns=["user_id", "item_id"])
    cooc = build_item_cooccurrence(empty, max_neighbors=5)
    assert cooc.empty
    assert tuple(cooc.columns) == COOCCURRENCE_COLUMNS


def test_single_item_per_user_has_no_pairs() -> None:
    """If every user interacted with only 1 product, no co-occurrence pairs exist."""
    df = pd.DataFrame({"user_id": ["U1", "U2"], "item_id": ["A", "B"]})
    cooc = build_item_cooccurrence(df, max_neighbors=5)
    assert cooc.empty


def test_save_and_load_cooccurrence_roundtrip(tmp_path: Path) -> None:
    """Saving to Parquet and reloading should produce an identical DataFrame."""
    cooc = build_item_cooccurrence(_example_training_interactions(), max_neighbors=5)
    out_file = save_item_cooccurrence(cooc, tmp_path / "item_cooccurrence.parquet")
    reloaded = load_item_cooccurrence(out_file)
    pd.testing.assert_frame_equal(cooc, reloaded)


def test_invalid_max_neighbors_raises() -> None:
    """max_neighbors < 1 must raise ValueError."""
    with pytest.raises(ValueError, match="max_neighbors"):
        build_item_cooccurrence(_example_training_interactions(), max_neighbors=0)
