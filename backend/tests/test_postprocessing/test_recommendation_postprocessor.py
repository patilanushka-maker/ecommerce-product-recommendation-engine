"""Comprehensive unit tests for Phase 13 recommendation post-processing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recommender.candidates.popularity import compute_product_popularity
from recommender.postprocessing import (
    POSTPROCESSED_COLUMNS,
    SCORE_TYPE_LIGHTGBM,
    SCORE_TYPE_POPULARITY,
    postprocess_recommendations,
)


def _sample_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4", "I5", "I6"],
            "title": ["Phone", "Laptop", "Headphones", "Jacket", "Sneakers", "Yoga Mat"],
            "category": ["Electronics", "Electronics", "Electronics", "Fashion", "Fashion", "Sports"],
            "brand": ["Voltix", "NovaTech", "Auralis", "Veloce", "LoomCraft", "ApexFit"],
            "price": [499.0, 999.0, 149.0, 89.0, 75.0, 35.0],
        }
    )


def _sample_popularity(catalog: pd.DataFrame) -> pd.DataFrame:
    events = pd.DataFrame(
        {
            "user_id": ["U2", "U2", "U3", "U3", "U4"],
            "item_id": ["I6", "I5", "I4", "I3", "I2"],
            # Popularity order: I6(5), I5(5) -> tie-break I5 then I6, I4(3), I3(3), I2(1), I1(0)
            "event": ["purchase", "purchase", "cart", "cart", "view"],
        }
    )
    return compute_product_popularity(catalog, events)


def test_seen_product_filtering_and_source_preservation() -> None:
    """Seen items must be excluded and recommendation_sources metadata preserved."""
    catalog = _sample_catalog()
    ranked = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1"],
            "item_id": ["I1", "I2", "I4"],
            "ranking_score": [0.95, 0.85, 0.70],
            "recommendation_sources": ["cooccurrence,content", "faiss", "popularity"],
        }
    )
    history = pd.DataFrame({"user_id": ["U1"], "item_id": ["I1"], "interaction_strength": [5.0]})

    out = postprocess_recommendations(
        "U1", ranked, catalog, train_interactions_df=history, top_n=5, max_per_category=3
    )

    assert tuple(out.columns) == POSTPROCESSED_COLUMNS
    assert "I1" not in set(out["item_id"])
    assert out["item_id"].tolist() == ["I2", "I4"]
    assert out["ranking_score"].tolist() == [pytest.approx(0.85), pytest.approx(0.70)]
    assert out["recommendation_sources"].tolist() == ["faiss", "popularity"]


def test_duplicate_removal_retains_highest_score() -> None:
    """Duplicate item_id entries must be deduplicated keeping the highest-scoring row."""
    catalog = _sample_catalog()
    ranked = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1"],
            "item_id": ["I1", "I1", "I4"],
            "ranking_score": [0.40, 0.90, 0.60],
            "recommendation_sources": ["popularity", "cooccurrence,faiss", "content"],
        }
    )

    out = postprocess_recommendations("U1", ranked, catalog, top_n=5)
    assert out["item_id"].tolist() == ["I1", "I4"]
    assert out.iloc[0]["ranking_score"] == pytest.approx(0.90)
    assert out.iloc[0]["recommendation_sources"] == "cooccurrence,faiss"


def test_category_diversity_preserves_order_and_handles_missing_category() -> None:
    """max_per_category caps repeated categories; missing category values are handled safely."""
    catalog = _sample_catalog().copy()
    catalog.loc[catalog["item_id"] == "I6", "category"] = None  # Missing category

    ranked = pd.DataFrame(
        {
            "user_id": ["U1"] * 5,
            "item_id": ["I1", "I2", "I3", "I4", "I6"],
            "ranking_score": [0.95, 0.90, 0.85, 0.80, 0.75],
            "recommendation_sources": ["cooccurrence"] * 5,
        }
    )

    out = postprocess_recommendations("U1", ranked, catalog, top_n=4, max_per_category=2)
    # I1 & I2 (Electronics) kept; I3 (3rd Electronics) skipped; I4 (Fashion) and I6 (None) kept
    assert out["item_id"].tolist() == ["I1", "I2", "I4", "I6"]
    assert pd.isna(out.iloc[3]["category"])


def test_top_n_selection_and_invalid_top_n_or_diversity() -> None:
    """Top-N caps results cleanly; zero/negative top_n or max_per_category raise ValueError."""
    catalog = _sample_catalog()
    ranked = pd.DataFrame(
        {
            "user_id": ["U1"] * 4,
            "item_id": ["I1", "I2", "I4", "I6"],
            "ranking_score": [0.9, 0.8, 0.7, 0.6],
        }
    )

    out = postprocess_recommendations("U1", ranked, catalog, top_n=2, max_per_category=3)
    assert len(out) == 2
    assert out["item_id"].tolist() == ["I1", "I2"]

    for bad_n in (0, -3, True):
        with pytest.raises(ValueError):
            postprocess_recommendations("U1", ranked, catalog, top_n=bad_n)  # type: ignore[arg-type]

    for bad_cap in (0, -1):
        with pytest.raises(ValueError):
            postprocess_recommendations("U1", ranked, catalog, top_n=3, max_per_category=bad_cap)


def test_popularity_fallback_excludes_seen_and_selected_and_handles_insufficient_pool() -> None:
    """Fallback fills missing slots using popularity while excluding seen & already-selected items."""
    catalog = _sample_catalog()
    pop = _sample_popularity(catalog)

    # Ranked pool only has I1 (Electronics); U1 already saw I5 (Fashion)
    ranked = pd.DataFrame(
        {
            "user_id": ["U1"],
            "item_id": ["I1"],
            "ranking_score": [0.95],
            "recommendation_sources": ["cooccurrence"],
        }
    )
    history = pd.DataFrame({"user_id": ["U1"], "item_id": ["I5"], "interaction_strength": [3.0]})

    out = postprocess_recommendations(
        "U1",
        ranked,
        catalog,
        train_interactions_df=history,
        popularity_df=pop,
        top_n=4,
        max_per_category=2,
    )

    assert len(out) == 4
    assert out["item_id"].is_unique
    assert "I5" not in set(out["item_id"])  # Seen item excluded from fallback
    assert out.iloc[0]["item_id"] == "I1"
    assert out.iloc[0]["recommendation_sources"] == "cooccurrence"
    # Fallback items carry popularity source labels
    assert all(
        src in {"category_popularity", "global_popularity"}
        for src in out.iloc[1:]["recommendation_sources"]
    )

    # Requesting more items than exist in catalogue returns all qualifying items safely
    oversized = postprocess_recommendations(
        "U1",
        ranked,
        catalog,
        train_interactions_df=history,
        popularity_df=pop,
        top_n=20,
        max_per_category=10,
    )
    assert len(oversized) == 5  # 6 catalogue items minus 1 seen item (I5)


def test_invalid_catalogue_items_filtered_and_deterministic_tie_breaking() -> None:
    """Unknown item IDs are dropped; equal scores break ties deterministically by item_id."""
    catalog = _sample_catalog()
    ranked = pd.DataFrame(
        {
            "user_id": ["U1"] * 4,
            "item_id": ["UNKNOWN_99", "I4", "I2", "I1"],
            "ranking_score": [1.0, 0.5, 0.5, 0.5],
            "recommendation_sources": ["faiss", "content", "content", "content"],
        }
    )

    run1 = postprocess_recommendations("U1", ranked, catalog, top_n=5, max_per_category=5)
    run2 = postprocess_recommendations("U1", ranked, catalog, top_n=5, max_per_category=5)

    pd.testing.assert_frame_equal(run1, run2)
    assert "UNKNOWN_99" not in set(run1["item_id"])
    assert run1["item_id"].tolist() == ["I1", "I2", "I4"]


def test_empty_candidates_empty_catalogue_and_missing_history() -> None:
    """Empty candidates fall back to popularity; empty catalogue returns empty schema; missing history is safe."""
    catalog = _sample_catalog()
    pop = _sample_popularity(catalog)

    # Empty candidates + no history (unknown/cold-start user) -> global popularity fallback
    cold_out = postprocess_recommendations(
        "U_NEW",
        pd.DataFrame(columns=["user_id", "item_id", "ranking_score"]),
        catalog,
        train_interactions_df=None,
        popularity_df=pop,
        top_n=3,
    )
    assert len(cold_out) == 3
    assert (cold_out["recommendation_sources"] == "global_popularity").all()

    # Empty candidates + no popularity -> empty output
    no_fb = postprocess_recommendations("U_NEW", None, catalog, popularity_df=None, top_n=3)
    assert no_fb.empty
    assert tuple(no_fb.columns) == POSTPROCESSED_COLUMNS

    # Empty catalogue -> empty output safely
    empty_cat = catalog.iloc[0:0]
    empty_out = postprocess_recommendations("U1", None, empty_cat, popularity_df=pop, top_n=3)
    assert empty_out.empty
    assert tuple(empty_out.columns) == POSTPROCESSED_COLUMNS


def test_validation_errors_for_missing_columns_duplicate_catalog_and_invalid_scores() -> None:
    """Missing columns, duplicate catalogue IDs, and NaN/Inf/non-numeric scores raise ValueError."""
    catalog = _sample_catalog()

    # Missing catalogue column
    with pytest.raises(ValueError, match="missing required columns"):
        postprocess_recommendations("U1", None, catalog.drop(columns=["price"]), top_n=3)

    # Duplicate catalogue item_id
    dup_cat = pd.concat([catalog, catalog.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate item_id"):
        postprocess_recommendations("U1", None, dup_cat, top_n=3)

    # Missing required candidate columns
    with pytest.raises(ValueError, match="missing required columns"):
        postprocess_recommendations("U1", pd.DataFrame({"item_id": ["I1"]}), catalog, top_n=3)

    # NaN / Inf / non-numeric scores
    for bad_score in (np.nan, np.inf, "high"):
        bad_ranked = pd.DataFrame({"item_id": ["I1"], "ranking_score": [bad_score]})
        with pytest.raises(ValueError):
            postprocess_recommendations("U1", bad_ranked, catalog, top_n=3)


def test_score_semantics_separate_lightgbm_and_popularity_fallback() -> None:
    """Primary LightGBM scores and fallback popularity scores must stay cleanly separated."""
    catalog = _sample_catalog()
    pop = _sample_popularity(catalog)

    ranked = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["I1", "I4"],
            "ranking_score": [0.123456, 0.054321],
            "recommendation_sources": ["cooccurrence,content", "faiss"],
        }
    )

    out = postprocess_recommendations(
        "U1",
        ranked,
        catalog,
        train_interactions_df=None,
        popularity_df=pop,
        top_n=4,
        max_per_category=2,
    )

    # Primary recommendations appear first with untouched LightGBM scores & NaN fallback_score
    primary = out.iloc[:2]
    assert primary["item_id"].tolist() == ["I1", "I4"]
    assert (primary["score_type"] == SCORE_TYPE_LIGHTGBM).all()
    assert primary["ranking_score"].tolist() == [
        pytest.approx(0.123456),
        pytest.approx(0.054321),
    ]
    assert primary["fallback_score"].isna().all()

    # Fallback recommendations appear after primary with NaN ranking_score & populated fallback_score
    fallback = out.iloc[2:]
    assert len(fallback) == 2
    assert (fallback["score_type"] == SCORE_TYPE_POPULARITY).all()
    assert fallback["ranking_score"].isna().all()
    assert fallback["fallback_score"].notna().all()
    assert (fallback["fallback_score"] >= 0.0).all()

    # Ordering remains deterministic and respects category diversity (max 2 per category)
    out_repeat = postprocess_recommendations(
        "U1",
        ranked,
        catalog,
        train_interactions_df=None,
        popularity_df=pop,
        top_n=4,
        max_per_category=2,
    )
    pd.testing.assert_frame_equal(out, out_repeat)
    assert int(out["category"].value_counts().max()) <= 2
