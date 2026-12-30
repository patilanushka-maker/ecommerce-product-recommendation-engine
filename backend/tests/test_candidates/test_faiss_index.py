"""Unit tests for FAISS IndexFlatIP building, searching, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recommender.candidates.faiss_index import (
    build_faiss_index,
    load_faiss_artifacts,
    save_faiss_artifacts,
    search_similar_by_vector,
)
from recommender.candidates.vector_projection import l2_normalize_vectors


def _sample_normalized_vectors() -> tuple[np.ndarray, list[str]]:
    raw = np.array(
        [
            [1.0, 0.0, 0.0],  # I1
            [0.9, 0.43589, 0.0],  # I2 (very close to I1)
            [0.0, 1.0, 0.0],  # I3 (orthogonal to I1)
            [0.0, 0.0, 0.0],  # I4 (zero vector)
        ],
        dtype=np.float32,
    )
    return l2_normalize_vectors(raw), ["I1", "I2", "I3", "I4"]


def test_build_search_self_exclusion_and_deterministic_ordering() -> None:
    """FAISS IndexFlatIP should return exact cosine matches, exclude self, and sort deterministically."""
    vecs, ids = _sample_normalized_vectors()
    bundle = build_faiss_index(vecs, ids)

    assert bundle.index.ntotal == 4
    assert bundle.item_to_index == {"I1": 0, "I2": 1, "I3": 2, "I4": 3}

    matches = search_similar_by_vector(bundle, vecs[0], top_k=3, exclude_item_id="I1")
    returned_ids = [m[0] for m in matches]
    assert "I1" not in returned_ids
    assert returned_ids[0] == "I2"
    assert matches[0][1] == pytest.approx(0.9, abs=1e-4)

    # I3 and I4 both have dot product 0.0 with I1 -> deterministic tie-break orders I3 before I4
    assert returned_ids[1:] == ["I3", "I4"]


def test_zero_query_vector_returns_empty_list() -> None:
    """Searching with an all-zero vector should return an empty list safely."""
    vecs, ids = _sample_normalized_vectors()
    bundle = build_faiss_index(vecs, ids)
    assert search_similar_by_vector(bundle, vecs[3], top_k=3, exclude_item_id="I4") == []


def test_invalid_dimensions_and_mapping_raise() -> None:
    """Invalid query vector dimensions or mismatched item_ids must raise ValueError."""
    vecs, ids = _sample_normalized_vectors()
    bundle = build_faiss_index(vecs, ids)

    with pytest.raises(ValueError, match="dimension"):
        search_similar_by_vector(bundle, np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    with pytest.raises(ValueError, match="does not match"):
        build_faiss_index(vecs, ["I1", "I2"])


def test_save_and_load_faiss_artifacts_consistency(tmp_path: Path) -> None:
    """Reloaded FAISS index must match original vectors, metadata, and search outputs."""
    vecs, ids = _sample_normalized_vectors()
    bundle = build_faiss_index(vecs, ids, metadata={"random_seed": 42})
    paths = save_faiss_artifacts(bundle, tmp_path)

    for key in (
        "product_vectors",
        "product_faiss_index",
        "faiss_item_mapping",
        "vector_projection_metadata",
    ):
        assert paths[key].is_file()

    reloaded = load_faiss_artifacts(tmp_path)
    assert reloaded.item_ids == bundle.item_ids
    assert reloaded.index.ntotal == bundle.index.ntotal
    assert np.allclose(reloaded.vectors, bundle.vectors)
    assert reloaded.metadata["faiss_index_type"] == "IndexFlatIP"
    assert reloaded.metadata["random_seed"] == 42

    orig_res = search_similar_by_vector(bundle, vecs[0], top_k=3, exclude_item_id="I1")
    reload_res = search_similar_by_vector(reloaded, reloaded.vectors[0], top_k=3, exclude_item_id="I1")
    assert orig_res == reload_res
