"""Dense vector projection and L2 normalization for FAISS product indexing.

Pipeline:
    Sparse TF-IDF matrix
      -> TruncatedSVD (reduces sparse dimensions to compact dense vectors)
      -> float32 NumPy array
      -> L2 normalization (makes inner product equal to cosine similarity)

Zero vectors are preserved as all-zeros without producing NaN or infinity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


@dataclass(frozen=True)
class ProjectedVectorsResult:
    """Validated dense L2-normalized product vectors and projection metadata."""

    vectors: np.ndarray
    item_ids: list[str]
    original_shape: tuple[int, int]
    n_components: int
    explained_variance_ratio_sum: float
    random_seed: int
    zero_vector_count: int


def l2_normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D float32 array, keeping zero rows as zeros.

    For any non-zero vector v, returns v / ||v||_2 so ||v||_2 == 1.0.
    Zero vectors remain all zeros (never dividing by zero -> no NaN/Inf).
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vector array, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Vector array must be non-empty, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Vector array contains NaN or infinite values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    normalized = np.zeros_like(arr, dtype=np.float32)
    non_zero_mask = (norms[:, 0] > 0.0)
    if np.any(non_zero_mask):
        normalized[non_zero_mask] = arr[non_zero_mask] / norms[non_zero_mask]

    return np.ascontiguousarray(normalized, dtype=np.float32)


def project_tfidf_vectors(
    tfidf_matrix: sparse.spmatrix | np.ndarray,
    item_ids: list[str],
    *,
    n_components: int = 64,
    random_seed: int = 42,
) -> ProjectedVectorsResult:
    """Project a sparse TF-IDF matrix into compact L2-normalized float32 vectors.

    Args:
        tfidf_matrix: 2D sparse or dense TF-IDF matrix with shape ``(n_items, n_terms)``.
        item_ids: Ordered list of unique product IDs matching matrix rows.
        n_components: Desired SVD output dimension (safely capped for small matrices).
        random_seed: Fixed random seed for reproducible TruncatedSVD.

    Returns:
        ``ProjectedVectorsResult`` containing contiguous float32 normalized vectors.
    """
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}.")

    if tfidf_matrix.ndim != 2:
        raise ValueError(f"tfidf_matrix must be 2D, got {tfidf_matrix.ndim}D.")

    n_samples, n_features = tfidf_matrix.shape
    if n_samples < 2:
        raise ValueError(f"tfidf_matrix must contain at least 2 products, got {n_samples}.")
    if n_features < 1:
        raise ValueError("tfidf_matrix must contain at least 1 feature column.")
    if len(item_ids) != n_samples:
        raise ValueError(
            f"item_ids length ({len(item_ids)}) does not match matrix rows ({n_samples})."
        )
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("item_ids must contain unique product IDs.")

    # Check numerical finiteness without modifying the caller's matrix
    if sparse.issparse(tfidf_matrix):
        if tfidf_matrix.nnz > 0 and not np.isfinite(tfidf_matrix.data).all():
            raise ValueError("Sparse tfidf_matrix contains NaN or infinite values.")
        matrix_csr = tfidf_matrix.tocsr()
    else:
        arr_check = np.asarray(tfidf_matrix)
        if not np.isfinite(arr_check).all():
            raise ValueError("Dense tfidf_matrix contains NaN or infinite values.")
        matrix_csr = sparse.csr_matrix(arr_check)

    # TruncatedSVD requires n_components < min(n_samples, n_features)
    max_svd_components = min(n_samples, n_features) - 1
    if max_svd_components >= 1:
        effective_components = min(n_components, max_svd_components)
        svd = TruncatedSVD(
            n_components=effective_components,
            random_state=random_seed,
        )
        projected = svd.fit_transform(matrix_csr).astype(np.float32)
        explained_sum = float(np.sum(svd.explained_variance_ratio_))
    else:
        # Degenerate 1-feature matrix: convert directly to dense float32
        effective_components = n_features
        projected = matrix_csr.toarray().astype(np.float32)
        explained_sum = 1.0

    normalized = l2_normalize_vectors(projected)
    if not np.isfinite(normalized).all():
        raise ValueError("Projected normalized vectors contain non-finite values.")

    norms = np.linalg.norm(normalized, axis=1)
    zero_count = int(np.sum(norms == 0.0))

    return ProjectedVectorsResult(
        vectors=normalized,
        item_ids=[str(i) for i in item_ids],
        original_shape=(int(n_samples), int(n_features)),
        n_components=int(effective_components),
        explained_variance_ratio_sum=round(explained_sum, 6),
        random_seed=int(random_seed),
        zero_vector_count=zero_count,
    )
