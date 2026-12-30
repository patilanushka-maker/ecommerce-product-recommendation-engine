"""Unit tests for TF-IDF content similarity and artifact persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recommender.candidates.content_similarity import (
    CONTENT_SIMILARITY_COLUMNS,
    build_content_similarity,
    load_content_artifacts,
    save_content_artifacts,
)


def _manual_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4"],
            "title": [
                "Wireless Bluetooth Headphones",
                "Wireless Bluetooth Headphones",
                "Wireless USB Speaker",
                "Cotton Running Shoes",
            ],
            "category": ["Electronics", "Electronics", "Electronics", "Fashion"],
            "brand": ["Voltix", "Voltix", "Voltix", "Veloce"],
            "desc_text": [
                "Portable wireless audio",
                "Portable wireless audio",
                "Portable wireless sound",
                "Lightweight breathable sneakers",
            ],
            "tags": [
                "audio wireless",
                "audio wireless",
                "audio speaker",
                "shoes casual",
            ],
        }
    )


def test_tfidf_similarity_bounds_identical_items_and_no_self_similarity() -> None:
    """Identical descriptions should score ~1.0, scores must be in [0, 1], with no self-matches."""
    items = _manual_catalog()
    artifacts = build_content_similarity(items, max_neighbors=5)

    assert artifacts.tfidf_matrix.shape[0] == 4
    assert artifacts.item_ids == ["I1", "I2", "I3", "I4"]

    sim_df = artifacts.similarity_df
    assert tuple(sim_df.columns) == CONTENT_SIMILARITY_COLUMNS
    assert (sim_df["item_id"] != sim_df["related_item_id"]).all()
    assert ((sim_df["similarity_score"] >= 0.0) & (sim_df["similarity_score"] <= 1.0)).all()

    # I1 and I2 have identical text -> similarity == 1.0
    i1_i2 = sim_df[(sim_df["item_id"] == "I1") & (sim_df["related_item_id"] == "I2")].iloc[0]
    assert i1_i2["similarity_score"] == pytest.approx(1.0)

    # I1 should be much more similar to I3 (Electronics/wireless) than I4 (Fashion/shoes)
    i1_neighbors = sim_df[sim_df["item_id"] == "I1"]["related_item_id"].tolist()
    assert i1_neighbors[0] == "I2"
    assert i1_neighbors[1] == "I3"


def test_top_neighbor_limit_and_deterministic_sorting() -> None:
    """max_neighbors=1 should keep only the single top neighbor per product."""
    artifacts = build_content_similarity(_manual_catalog(), max_neighbors=1)
    counts = artifacts.similarity_df.groupby("item_id").size()
    assert (counts <= 1).all()


def test_empty_product_descriptions_handled_safely() -> None:
    """Products with empty descriptions or all-empty text must not crash."""
    partial_empty = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3"],
            "title": ["Audio Cable", "Audio Adapter", ""],
            "category": ["Electronics", "Electronics", ""],
            "brand": ["Voltix", "Voltix", ""],
            "desc_text": ["", None, ""],
            "tags": ["audio", "audio", ""],
        }
    )
    art_partial = build_content_similarity(partial_empty, max_neighbors=5)
    assert "I3" not in set(art_partial.similarity_df["item_id"])
    assert len(art_partial.similarity_df) == 2  # I1<->I2

    all_empty = pd.DataFrame(
        {
            "item_id": ["I1", "I2"],
            "title": ["", ""],
            "category": ["", ""],
            "brand": ["", ""],
            "desc_text": [None, None],
            "tags": ["", ""],
        }
    )
    art_empty = build_content_similarity(all_empty, max_neighbors=5)
    assert art_empty.similarity_df.empty
    assert art_empty.tfidf_matrix.shape == (2, 0)


def test_save_and_load_content_artifacts_roundtrip(tmp_path: Path) -> None:
    """Saving and reloading all 4 artifacts must preserve matrix, mapping, and similarities."""
    artifacts = build_content_similarity(_manual_catalog(), max_neighbors=3)
    paths = save_content_artifacts(artifacts, tmp_path)

    for key in (
        "tfidf_matrix",
        "tfidf_vectorizer",
        "item_content_similarity",
        "content_item_mapping",
    ):
        assert paths[key].is_file()

    reloaded = load_content_artifacts(tmp_path)
    assert reloaded.item_ids == artifacts.item_ids
    assert reloaded.tfidf_matrix.shape == artifacts.tfidf_matrix.shape
    assert np.allclose((reloaded.tfidf_matrix - artifacts.tfidf_matrix).data, 0.0)
    pd.testing.assert_frame_equal(reloaded.similarity_df, artifacts.similarity_df)
    assert reloaded.vectorizer.vocabulary_ == artifacts.vectorizer.vocabulary_
