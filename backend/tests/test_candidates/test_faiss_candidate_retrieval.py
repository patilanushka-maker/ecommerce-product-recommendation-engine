"""Unit tests for product-to-product FAISS similarity retrieval."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recommender.candidates.faiss_candidate_retrieval import (
    FAISS_RETRIEVAL_COLUMNS,
    retrieve_similar_products,
)
from recommender.candidates.faiss_index import build_faiss_index
from recommender.candidates.vector_projection import l2_normalize_vectors


def _sample_bundle():
    raw = np.array(
        [
            [1.0, 0.0, 0.0],  # I1
            [0.8, 0.6, 0.0],  # I2
            [0.8, 0.6, 0.0],  # I3 (ties with I2)
            [0.0, 0.0, 0.0],  # I4 (zero vector)
        ],
        dtype=np.float32,
    )
    return build_faiss_index(l2_normalize_vectors(raw), ["I1", "I2", "I3", "I4"])


def test_retrieve_similar_products_excludes_self_and_sorts_deterministically() -> None:
    """Retrieved DataFrame should exclude self, respect top_k, and tie-break by item_id."""
    bundle = _sample_bundle()
    res = retrieve_similar_products("I1", bundle, top_k=2)

    assert tuple(res.columns) == FAISS_RETRIEVAL_COLUMNS
    assert len(res) == 2
    assert "I1" not in set(res["item_id"])
    assert res["item_id"].tolist() == ["I2", "I3"]
    assert res["similarity_score"].tolist() == [pytest.approx(0.8), pytest.approx(0.8)]


def test_retrieve_unknown_empty_and_zero_vector_products_return_empty() -> None:
    """Unknown IDs, blank IDs, and zero-vector products must return an empty DataFrame cleanly."""
    bundle = _sample_bundle()

    for query in ("I999", "", "   ", "I4"):
        res = retrieve_similar_products(query, bundle, top_k=5)
        assert isinstance(res, pd.DataFrame)
        assert res.empty
        assert tuple(res.columns) == FAISS_RETRIEVAL_COLUMNS


def test_retrieve_invalid_top_k_raises() -> None:
    """top_k < 1 must raise ValueError."""
    bundle = _sample_bundle()
    with pytest.raises(ValueError, match="top_k"):
        retrieve_similar_products("I1", bundle, top_k=0)
