"""Content-based product similarity using TF-IDF and cosine similarity.

How TF-IDF + Cosine Similarity works:
    1. Each product's combined text (title, category, brand, description, tags)
       is converted into a sparse numerical vector using TF-IDF:
       - TF (Term Frequency): how often a word appears in this product's text.
       - IDF (Inverse Document Frequency): down-weights common words and boosts
         distinctive product words (e.g., "wireless", "yoga", "ceramic").
    2. Because ``TfidfVectorizer(norm="l2")`` produces unit-length vectors
       (||A|| = ||B|| = 1), cosine similarity simplifies to a fast sparse dot
       product:
           Similarity(A, B) = (A . B) / (||A|| * ||B||) = A . B

Cold-start benefit:
    This runs on the ENTIRE product catalog, so brand-new products with zero
    user interactions still receive accurate content neighbors immediately.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender.candidates.text_preprocessing import build_product_text
from recommender.utils.paths import ensure_directory

CONTENT_SIMILARITY_COLUMNS: tuple[str, ...] = (
    "item_id",
    "related_item_id",
    "similarity_score",
)


@dataclass(frozen=True)
class ContentSimilarityArtifacts:
    """Bundle of fitted TF-IDF artifacts and top-neighbour content similarities."""

    tfidf_matrix: sparse.csr_matrix
    vectorizer: TfidfVectorizer
    similarity_df: pd.DataFrame
    item_ids: list[str]


def _empty_similarity_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": pd.Series(dtype="string"),
            "related_item_id": pd.Series(dtype="string"),
            "similarity_score": pd.Series(dtype="float64"),
        }
    )


def fit_tfidf_vectors(
    items_df: pd.DataFrame,
    *,
    max_features: int | None = 5000,
) -> tuple[sparse.csr_matrix, TfidfVectorizer, list[str]]:
    """Fit a TF-IDF vectorizer on all catalog products and return sparse vectors.

    Safely handles catalogs where some or all products have empty descriptions.
    """
    if "item_id" not in items_df.columns:
        raise ValueError("items_df must contain an 'item_id' column.")
    if items_df.empty:
        raise ValueError("items_df is empty; cannot fit TF-IDF vectors.")

    item_ids = items_df["item_id"].astype(str).tolist()
    texts = build_product_text(items_df).tolist()

    vectorizer = TfidfVectorizer(
        lowercase=False,  # Already normalized in build_product_text
        norm="l2",
        max_features=max_features,
    )

    if not any(text.strip() for text in texts):
        # All products have empty text: return a valid 0-feature sparse matrix without crashing
        empty_matrix = sparse.csr_matrix((len(item_ids), 0), dtype=np.float64)
        return empty_matrix, vectorizer, item_ids

    tfidf_matrix = vectorizer.fit_transform(texts).tocsr()
    return tfidf_matrix, vectorizer, item_ids


def compute_top_content_neighbors(
    tfidf_matrix: sparse.csr_matrix,
    item_ids: list[str],
    *,
    max_neighbors: int = 20,
) -> pd.DataFrame:
    """Compute top-N cosine-similar neighbors per product row-by-row (sparse).

    Avoids creating a full N x N dense matrix in memory. Excludes self-similarity
    and sorts deterministically by descending similarity then ascending item_id.
    """
    if max_neighbors < 1:
        raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}.")
    if tfidf_matrix.shape[0] != len(item_ids):
        raise ValueError(
            f"Row count mismatch: tfidf_matrix has {tfidf_matrix.shape[0]} rows, "
            f"but item_ids has {len(item_ids)} entries."
        )

    num_items, num_features = tfidf_matrix.shape
    if num_items < 2 or num_features == 0:
        return _empty_similarity_df()

    matrix_t = tfidf_matrix.T.tocsc()
    rows: list[dict[str, object]] = []

    for idx in range(num_items):
        row_vec = tfidf_matrix.getrow(idx)
        if row_vec.nnz == 0:
            # Product has no meaningful text tokens -> skip safely
            continue

        # Sparse dot product with all L2-normalized vectors gives exact cosine similarity
        sims_row = (row_vec @ matrix_t).tocoo()
        scored: list[tuple[float, str]] = []
        for other_idx, raw_score in zip(sims_row.col, sims_row.data):
            if other_idx == idx:
                continue  # Exclude self-similarity
            score = min(1.0, max(0.0, float(raw_score)))
            if score <= 0.0:
                continue
            scored.append((score, item_ids[other_idx]))

        if not scored:
            continue

        top_neighbors = heapq.nsmallest(
            max_neighbors,
            scored,
            key=lambda entry: (-entry[0], entry[1]),
        )
        src_item = item_ids[idx]
        for score, related_item in top_neighbors:
            rows.append(
                {
                    "item_id": src_item,
                    "related_item_id": related_item,
                    "similarity_score": round(score, 6),
                }
            )

    if not rows:
        return _empty_similarity_df()

    result = pd.DataFrame(rows, columns=list(CONTENT_SIMILARITY_COLUMNS))
    result["similarity_score"] = result["similarity_score"].astype(float)
    return result


def build_content_similarity(
    items_df: pd.DataFrame,
    *,
    max_neighbors: int = 20,
    max_features: int | None = 5000,
) -> ContentSimilarityArtifacts:
    """Run full TF-IDF vectorization and top-neighbour content similarity computation."""
    tfidf_matrix, vectorizer, item_ids = fit_tfidf_vectors(
        items_df, max_features=max_features
    )
    similarity_df = compute_top_content_neighbors(
        tfidf_matrix, item_ids, max_neighbors=max_neighbors
    )
    return ContentSimilarityArtifacts(
        tfidf_matrix=tfidf_matrix,
        vectorizer=vectorizer,
        similarity_df=similarity_df,
        item_ids=item_ids,
    )


def save_content_artifacts(
    artifacts: ContentSimilarityArtifacts,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Save TF-IDF matrix, vectorizer, top-neighbour Parquet, and item mapping JSON."""
    out = ensure_directory(Path(output_dir))
    paths = {
        "tfidf_matrix": out / "tfidf_matrix.npz",
        "tfidf_vectorizer": out / "tfidf_vectorizer.joblib",
        "item_content_similarity": out / "item_content_similarity.parquet",
        "content_item_mapping": out / "content_item_mapping.json",
    }

    sparse.save_npz(paths["tfidf_matrix"], artifacts.tfidf_matrix)
    joblib.dump(artifacts.vectorizer, paths["tfidf_vectorizer"])
    artifacts.similarity_df.to_parquet(paths["item_content_similarity"], index=False)

    mapping_payload = {
        "item_ids": artifacts.item_ids,
        "item_to_index": {item_id: idx for idx, item_id in enumerate(artifacts.item_ids)},
    }
    paths["content_item_mapping"].write_text(
        json.dumps(mapping_payload, indent=2), encoding="utf-8"
    )
    return paths


def load_content_artifacts(input_dir: Path | str) -> ContentSimilarityArtifacts:
    """Reload all four saved TF-IDF content similarity artifacts."""
    directory = Path(input_dir)
    matrix_path = directory / "tfidf_matrix.npz"
    vec_path = directory / "tfidf_vectorizer.joblib"
    sim_path = directory / "item_content_similarity.parquet"
    map_path = directory / "content_item_mapping.json"

    for path in (matrix_path, vec_path, sim_path, map_path):
        if not path.exists():
            raise FileNotFoundError(f"Content similarity artifact not found: '{path}'.")

    tfidf_matrix = sparse.load_npz(matrix_path).tocsr()
    vectorizer: TfidfVectorizer = joblib.load(vec_path)
    similarity_df = pd.read_parquet(sim_path)
    mapping_payload = json.loads(map_path.read_text(encoding="utf-8"))
    item_ids: list[str] = [str(item) for item in mapping_payload["item_ids"]]

    return ContentSimilarityArtifacts(
        tfidf_matrix=tfidf_matrix,
        vectorizer=vectorizer,
        similarity_df=similarity_df,
        item_ids=item_ids,
    )
