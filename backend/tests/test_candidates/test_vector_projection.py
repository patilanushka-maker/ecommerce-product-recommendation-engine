"""Unit tests for TruncatedSVD vector projection and L2 normalization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from recommender.candidates.vector_projection import (
    l2_normalize_vectors,
    project_tfidf_vectors,
)


def _synthetic_tfidf() -> tuple[sparse.csr_matrix, list[str]]:
    data = np.array(
        [
            [0.8, 0.6, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.7, 0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.9, 0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.6, 0.8],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Zero vector
        ],
        dtype=np.float64,
    )
    return sparse.csr_matrix(data), ["I1", "I2", "I3", "I4", "I5"]


def test_project_tfidf_vectors_dimensions_normalization_and_zero_vector() -> None:
    """Projection should cap components safely, L2-normalize non-zero rows, and keep zero rows finite."""
    mat, item_ids = _synthetic_tfidf()
    result = project_tfidf_vectors(mat, item_ids, n_components=64, random_seed=42)

    # min(5, 6) - 1 = 4 components max
    assert result.original_shape == (5, 6)
    assert result.n_components == 4
    assert result.vectors.shape == (5, 4)
    assert result.vectors.dtype == np.float32
    assert result.item_ids == item_ids
    assert np.isfinite(result.vectors).all()

    norms = np.linalg.norm(result.vectors, axis=1)
    assert np.allclose(norms[:4], 1.0, atol=1e-5)
    assert norms[4] == pytest.approx(0.0)
    assert result.zero_vector_count == 1


def test_l2_normalize_vectors_rejects_nan_and_inf() -> None:
    """Non-finite inputs must raise ValueError."""
    bad = np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN or infinite"):
        l2_normalize_vectors(bad)


def test_project_tfidf_vectors_invalid_inputs_raise() -> None:
    """Mismatched item_ids, duplicate IDs, and empty/non-finite matrices must raise ValueError."""
    mat, item_ids = _synthetic_tfidf()

    with pytest.raises(ValueError, match="does not match"):
        project_tfidf_vectors(mat, ["I1", "I2"])

    with pytest.raises(ValueError, match="unique"):
        project_tfidf_vectors(mat, ["I1", "I1", "I3", "I4", "I5"])

    with pytest.raises(ValueError, match="at least 1 feature"):
        project_tfidf_vectors(sparse.csr_matrix((3, 0)), ["I1", "I2", "I3"])

    nan_mat = sparse.csr_matrix(np.array([[1.0, np.nan], [0.5, 0.5]]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        project_tfidf_vectors(nan_mat, ["I1", "I2"])
