"""Unit tests for end-to-end hybrid candidate generation across warm, cold, and unknown users."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recommender.candidates.candidate_fusion import HYBRID_CANDIDATE_COLUMNS
from recommender.candidates.cooccurrence import build_item_cooccurrence
from recommender.candidates.faiss_index import build_faiss_index
from recommender.candidates.hybrid_candidate_generator import (
    generate_hybrid_candidates,
    generate_hybrid_candidates_with_diagnostics,
)
from recommender.candidates.popularity import compute_product_popularity
from recommender.candidates.vector_projection import l2_normalize_vectors


def _build_small_world():
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4", "I5"],
            "category": ["Electronics", "Electronics", "Electronics", "Fashion", "Books"],
        }
    )
    train_events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U2", "U3"],
            "item_id": ["I1", "I2", "I1", "I2", "I3", "I4"],
            "event": ["purchase", "view", "view", "cart", "purchase", "purchase"],
        }
    )
    train_interactions = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U2", "U3"],
            "item_id": ["I1", "I2", "I1", "I2", "I3", "I4"],
            "interaction_strength": [5.0, 1.0, 1.0, 3.0, 5.0, 5.0],
        }
    )
    cooc = build_item_cooccurrence(train_interactions, max_neighbors=5)
    content_sim = pd.DataFrame(
        {
            "item_id": ["I1", "I1", "I2"],
            "related_item_id": ["I3", "I5", "I3"],
            "similarity_score": [0.9, 0.4, 0.8],
        }
    )
    vecs = l2_normalize_vectors(
        np.array(
            [
                [1.0, 0.0, 0.0],  # I1
                [0.9, 0.4, 0.0],  # I2
                [0.8, 0.6, 0.0],  # I3 (very close to I1 & I2)
                [0.0, 1.0, 0.0],  # I4
                [0.0, 0.0, 1.0],  # I5
            ],
            dtype=np.float32,
        )
    )
    faiss_bundle = build_faiss_index(vecs, ["I1", "I2", "I3", "I4", "I5"])
    pop = compute_product_popularity(items, train_events)
    return train_interactions, cooc, content_sim, faiss_bundle, pop


def test_warm_user_hybrid_excludes_seen_deduplicates_and_combines_all_sources() -> None:
    """Warm user U1 (saw I1, I2) should get I3 boosted by all 4 sources and never see I1 or I2."""
    interactions, cooc, content_sim, faiss_bundle, pop = _build_small_world()

    res = generate_hybrid_candidates_with_diagnostics(
        "U1",
        train_interactions_df=interactions,
        cooccurrence_df=cooc,
        content_similarity_df=content_sim,
        faiss_bundle=faiss_bundle,
        popularity_df=pop,
        max_candidates=5,
    )

    df = res.candidates
    assert tuple(df.columns) == HYBRID_CANDIDATE_COLUMNS
    assert df["item_id"].is_unique
    assert "I1" not in set(df["item_id"])
    assert "I2" not in set(df["item_id"])

    # I3 is top-1 across cooccurrence, content, faiss, and popularity -> must be #1
    assert df.iloc[0]["item_id"] == "I3"
    assert df.iloc[0]["recommendation_sources"] == "cooccurrence,content,faiss,popularity"
    assert df.iloc[0]["hybrid_score"] == pytest.approx(1.0)


def test_cold_start_and_unknown_users_fallback_to_popularity_only() -> None:
    """Cold-start and unknown users should receive popularity candidates without FAISS/history errors."""
    interactions, cooc, content_sim, faiss_bundle, pop = _build_small_world()

    cold = generate_hybrid_candidates_with_diagnostics(
        "U_COLD",
        train_interactions_df=interactions,
        cooccurrence_df=cooc,
        content_similarity_df=content_sim,
        faiss_bundle=faiss_bundle,
        popularity_df=pop,
        max_candidates=3,
    )
    assert cold.source_counts == {"cooccurrence": 0, "content": 0, "faiss": 0, "popularity": 5}
    assert len(cold.candidates) == 3
    assert (cold.candidates["recommendation_sources"] == "popularity").all()


def test_missing_or_empty_sources_do_not_break_pipeline() -> None:
    """Hybrid generator should still work if some sources are None/empty, or return empty if all are empty."""
    interactions, _, _, _, pop = _build_small_world()

    partial = generate_hybrid_candidates(
        "U1",
        train_interactions_df=interactions,
        cooccurrence_df=None,
        content_similarity_df=None,
        faiss_bundle=None,
        popularity_df=pop,
        max_candidates=3,
    )
    assert not partial.empty
    assert "I1" not in set(partial["item_id"])
    assert "I2" not in set(partial["item_id"])

    all_empty = generate_hybrid_candidates(
        "U1",
        train_interactions_df=None,
        cooccurrence_df=None,
        content_similarity_df=None,
        faiss_bundle=None,
        popularity_df=None,
        max_candidates=5,
    )
    assert all_empty.empty
    assert tuple(all_empty.columns) == HYBRID_CANDIDATE_COLUMNS
