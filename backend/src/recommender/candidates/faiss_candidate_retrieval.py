"""Product-to-product nearest-neighbour retrieval using the FAISS index.

Given a single ``item_id``, retrieves its top-K most similar products from
``FaissIndexBundle`` while excluding the queried product itself.
"""

from __future__ import annotations

import pandas as pd

from recommender.candidates.faiss_index import FaissIndexBundle, search_similar_by_vector

FAISS_RETRIEVAL_COLUMNS: tuple[str, ...] = ("item_id", "similarity_score")


def _empty_retrieval_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": pd.Series(dtype="string"),
            "similarity_score": pd.Series(dtype="float64"),
        }
    )


def retrieve_similar_products(
    item_id: str,
    bundle: FaissIndexBundle,
    *,
    top_k: int = 10,
) -> pd.DataFrame:
    """Retrieve top-K nearest-neighbour products for ``item_id`` via FAISS.

    Args:
        item_id: Query product identifier.
        bundle: Loaded ``FaissIndexBundle``.
        top_k: Maximum number of similar products to return.

    Returns:
        DataFrame with columns ``item_id`` and ``similarity_score``, sorted by
        descending similarity and ascending ``item_id``. Returns an empty
        DataFrame for unknown products or zero-vector products.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if not str(item_id).strip():
        return _empty_retrieval_df()

    query_id = str(item_id)
    row_idx = bundle.item_to_index.get(query_id)
    if row_idx is None:
        return _empty_retrieval_df()

    query_vector = bundle.vectors[row_idx]
    matches = search_similar_by_vector(
        bundle,
        query_vector,
        top_k=top_k,
        exclude_item_id=query_id,
    )
    if not matches:
        return _empty_retrieval_df()

    rows = [
        {"item_id": neighbor_id, "similarity_score": score}
        for neighbor_id, score in matches
    ]
    return pd.DataFrame(rows, columns=list(FAISS_RETRIEVAL_COLUMNS))
