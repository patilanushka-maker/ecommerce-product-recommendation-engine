"""FAISS IndexFlatIP construction, exact inner-product search, and persistence.

Why IndexFlatIP:
    ``faiss.IndexFlatIP`` performs exact inner-product (dot product) search over
    dense float32 vectors. When every vector is L2-normalized (||v||_2 = 1),
    the inner product equals exact cosine similarity:
        dot(A, B) = cos(A, B)
    For a small catalog (200 products), exact search is fast, deterministic,
    and avoids unnecessary approximation tuning.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import sklearn

from recommender.utils.paths import ensure_directory

COSINE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class FaissIndexBundle:
    """In-memory bundle holding a FAISS IndexFlatIP, vectors, mapping, and metadata."""

    index: faiss.Index
    vectors: np.ndarray
    item_ids: list[str]
    item_to_index: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_vectors_and_mapping(
    vectors: np.ndarray,
    item_ids: list[str],
) -> np.ndarray:
    """Validate 2D float32 finite vectors and 1-to-1 unique item_id mapping."""
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D float32 vectors, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Vectors contain NaN or infinite values.")
    if len(item_ids) != arr.shape[0]:
        raise ValueError(
            f"item_ids length ({len(item_ids)}) does not match vector count ({arr.shape[0]})."
        )
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("item_ids must contain unique product identifiers.")
    return arr


def build_faiss_index(
    vectors: np.ndarray,
    item_ids: list[str],
    *,
    metadata: dict[str, Any] | None = None,
) -> FaissIndexBundle:
    """Create a FAISS ``IndexFlatIP`` and index all product vectors in row order."""
    arr = _validate_vectors_and_mapping(vectors, item_ids)
    dim = int(arr.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(arr)

    if index.ntotal != len(item_ids):
        raise RuntimeError(
            f"FAISS index count mismatch: expected {len(item_ids)}, got {index.ntotal}."
        )

    clean_ids = [str(item) for item in item_ids]
    item_to_index = {item_id: row_idx for row_idx, item_id in enumerate(clean_ids)}

    full_metadata: dict[str, Any] = {
        "indexed_products": len(clean_ids),
        "projected_vector_dimensions": [int(arr.shape[0]), dim],
        "normalization_method": "l2",
        "faiss_index_type": "IndexFlatIP",
        "library_versions": {
            "faiss": getattr(faiss, "__version__", "unknown"),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    if metadata:
        full_metadata.update(metadata)

    return FaissIndexBundle(
        index=index,
        vectors=arr,
        item_ids=clean_ids,
        item_to_index=item_to_index,
        metadata=full_metadata,
    )


def search_similar_by_vector(
    bundle: FaissIndexBundle,
    query_vector: np.ndarray,
    *,
    top_k: int = 10,
    exclude_item_id: str | None = None,
) -> list[tuple[str, float]]:
    """Search the FAISS index for nearest neighbours of ``query_vector``.

    Returns deterministically sorted ``(item_id, similarity_score)`` tuples,
    excluding ``exclude_item_id`` if provided. Zero vectors return an empty list.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if bundle.index.ntotal == 0:
        return []

    q = np.asarray(query_vector, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if q.ndim != 2 or q.shape[0] != 1 or q.shape[1] != bundle.index.d:
        raise ValueError(
            f"Query vector must have dimension {bundle.index.d}, got shape {q.shape}."
        )
    if not np.isfinite(q).all():
        raise ValueError("Query vector contains NaN or infinite values.")

    # Zero vector has undefined cosine direction -> return no neighbours safely
    if float(np.linalg.norm(q)) == 0.0:
        return []

    q_contig = np.ascontiguousarray(q, dtype=np.float32)
    extra = 1 if exclude_item_id is not None else 0
    fetch_k = min(int(bundle.index.ntotal), top_k + extra)

    scores, indices = bundle.index.search(q_contig, fetch_k)

    results: list[tuple[str, float]] = []
    for raw_score, row_idx in zip(scores[0], indices[0]):
        if row_idx < 0 or row_idx >= len(bundle.item_ids):
            continue
        candidate_id = bundle.item_ids[int(row_idx)]
        if exclude_item_id is not None and candidate_id == str(exclude_item_id):
            continue

        score = float(raw_score)
        if not np.isfinite(score):
            raise ValueError(f"Non-finite similarity score returned for '{candidate_id}'.")
        if score < -1.0 - COSINE_TOLERANCE or score > 1.0 + COSINE_TOLERANCE:
            raise ValueError(
                f"Similarity score {score} for '{candidate_id}' outside valid cosine range [-1, 1]."
            )
        clamped = min(1.0, max(-1.0, score))
        results.append((candidate_id, round(clamped, 6)))

    # Deterministic sorting: descending similarity, then ascending item_id
    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:top_k]


def save_faiss_artifacts(
    bundle: FaissIndexBundle,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Persist vectors, FAISS index, item mapping, and projection metadata."""
    out = ensure_directory(Path(output_dir))
    paths = {
        "product_vectors": out / "product_vectors.npy",
        "product_faiss_index": out / "product_faiss.index",
        "faiss_item_mapping": out / "faiss_item_mapping.json",
        "vector_projection_metadata": out / "vector_projection_metadata.json",
    }

    np.save(paths["product_vectors"], bundle.vectors)
    faiss.write_index(bundle.index, str(paths["product_faiss_index"]))

    mapping_payload = {
        "item_ids": bundle.item_ids,
        "item_to_index": bundle.item_to_index,
    }
    paths["faiss_item_mapping"].write_text(
        json.dumps(mapping_payload, indent=2), encoding="utf-8"
    )
    paths["vector_projection_metadata"].write_text(
        json.dumps(bundle.metadata, indent=2), encoding="utf-8"
    )
    return paths


def load_faiss_artifacts(input_dir: Path | str) -> FaissIndexBundle:
    """Reload persisted FAISS index, vectors, item mapping, and metadata."""
    directory = Path(input_dir)
    vec_path = directory / "product_vectors.npy"
    idx_path = directory / "product_faiss.index"
    map_path = directory / "faiss_item_mapping.json"
    meta_path = directory / "vector_projection_metadata.json"

    for path in (vec_path, idx_path, map_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(f"FAISS artifact not found: '{path}'.")

    vectors = np.ascontiguousarray(np.load(vec_path), dtype=np.float32)
    index = faiss.read_index(str(idx_path))
    mapping_payload = json.loads(map_path.read_text(encoding="utf-8"))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    item_ids = [str(item) for item in mapping_payload["item_ids"]]
    _validate_vectors_and_mapping(vectors, item_ids)

    if index.ntotal != len(item_ids) or index.d != vectors.shape[1]:
        raise ValueError(
            f"Reloaded FAISS index shape ({index.ntotal}, {index.d}) does not match "
            f"vectors shape {vectors.shape}."
        )

    item_to_index = {item_id: row_idx for row_idx, item_id in enumerate(item_ids)}
    return FaissIndexBundle(
        index=index,
        vectors=vectors,
        item_ids=item_ids,
        item_to_index=item_to_index,
        metadata=metadata,
    )
