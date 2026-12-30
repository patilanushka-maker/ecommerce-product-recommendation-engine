"""Unit tests for global and category product popularity calculation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from recommender.candidates.popularity import (
    POPULARITY_COLUMNS,
    compute_product_popularity,
    load_product_popularity,
    save_product_popularity,
)


def _manual_catalog_and_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4", "I5"],
            "category": ["Electronics", "Electronics", "Fashion", "Fashion", "Books"],
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U3", "U2", "U1"],
            "item_id": ["I1", "I1", "I2", "I2", "I3", "I4"],
            # I1: view(1) + purchase(5) = 6 (1 user)
            # I2: cart(3) + cart(3)     = 6 (2 users) -> ties I1 on score; I1 beats I2 by item_id
            # I3: purchase(5)           = 5 (1 user)
            # I4: view(1)               = 1 (1 user)
            # I5: 0 interactions        = 0 (0 users)
            "event": ["view", "purchase", "cart", "cart", "purchase", "view"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-02T10:00:00Z",
                "2025-01-02T11:00:00Z",
                "2025-01-03T10:00:00Z",
                "2025-01-04T10:00:00Z",
            ],
        }
    )
    return items, events


def test_popularity_weights_counts_ranks_tie_breaking_and_zero_items() -> None:
    """Weights, unique users, global/category ranks, tie-breaks, and zero-event items should be exact."""
    items, events = _manual_catalog_and_events()
    pop = compute_product_popularity(items, events)

    assert tuple(pop.columns) == POPULARITY_COLUMNS
    assert len(pop) == 5
    assert pop["item_id"].is_unique

    # Global rank order: I1 (6), I2 (6, tie-broken after I1), I3 (5), I4 (1), I5 (0)
    assert pop["item_id"].tolist() == ["I1", "I2", "I3", "I4", "I5"]
    assert pop["global_rank"].tolist() == [1, 2, 3, 4, 5]

    indexed = pop.set_index("item_id")
    assert indexed.loc["I1", "popularity_score"] == pytest.approx(6.0)
    assert indexed.loc["I1", "view_count"] == 1
    assert indexed.loc["I1", "purchase_count"] == 1
    assert indexed.loc["I1", "unique_users"] == 1
    assert indexed.loc["I1", "category_rank"] == 1

    assert indexed.loc["I2", "popularity_score"] == pytest.approx(6.0)
    assert indexed.loc["I2", "cart_count"] == 2
    assert indexed.loc["I2", "unique_users"] == 2
    assert indexed.loc["I2", "category_rank"] == 2

    assert indexed.loc["I3", "category_rank"] == 1
    assert indexed.loc["I4", "category_rank"] == 2

    # Zero-interaction item I5 preserved with 0 popularity
    assert indexed.loc["I5", "total_interactions"] == 0
    assert indexed.loc["I5", "popularity_score"] == pytest.approx(0.0)
    assert indexed.loc["I5", "category_rank"] == 1


def test_empty_catalogue_returns_empty_schema() -> None:
    """Empty product catalogue should return an empty DataFrame with expected columns."""
    empty_items = pd.DataFrame(columns=["item_id", "category"])
    _, events = _manual_catalog_and_events()
    pop = compute_product_popularity(empty_items, events)
    assert pop.empty
    assert tuple(pop.columns) == POPULARITY_COLUMNS


def test_duplicate_catalogue_item_ids_raise() -> None:
    """Duplicate item_id in items_df must raise ValueError."""
    bad_items = pd.DataFrame({"item_id": ["I1", "I1"], "category": ["Books", "Books"]})
    with pytest.raises(ValueError, match="duplicate"):
        compute_product_popularity(bad_items, pd.DataFrame(columns=["user_id", "item_id", "event"]))


def test_save_and_load_popularity_roundtrip(tmp_path: Path) -> None:
    """Saving and reloading product_popularity.parquet should preserve exact DataFrame."""
    items, events = _manual_catalog_and_events()
    pop = compute_product_popularity(items, events)
    saved = save_product_popularity(pop, tmp_path / "product_popularity.parquet")
    reloaded = load_product_popularity(saved)
    pd.testing.assert_frame_equal(pop, reloaded)
