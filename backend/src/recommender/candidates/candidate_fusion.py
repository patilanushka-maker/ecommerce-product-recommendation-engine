"""Rank-based hybrid candidate fusion combining multiple recommendation sources.

Why rank-based normalization (1 / rank):
    Different candidate generators output scores on completely different scales
    (e.g., popularity scores ~100, co-occurrence scores ~5, FAISS cosine ~0.8).
    Adding raw scores directly would let popularity dominate every ranking.

    Instead, each source ranks its own deduplicated candidates from 1 to N
    and assigns:
        normalized_rank_score = 1 / rank

    The final hybrid score is the weighted sum of normalized rank scores:
        hybrid_score =
            w_cooc    * cooccurrence_rank_score
          + w_content * content_rank_score
          + w_faiss   * faiss_rank_score
          + w_pop     * popularity_rank_score

    Candidates missing from a source receive 0.0 from that source.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from recommender.utils.validation import validate_non_negative_weights

SOURCE_COOCCURRENCE = "cooccurrence"
SOURCE_CONTENT = "content"
SOURCE_FAISS = "faiss"
SOURCE_POPULARITY = "popularity"

ORDERED_SOURCES: tuple[str, ...] = (
    SOURCE_COOCCURRENCE,
    SOURCE_CONTENT,
    SOURCE_FAISS,
    SOURCE_POPULARITY,
)

DEFAULT_HYBRID_WEIGHTS: dict[str, float] = {
    SOURCE_COOCCURRENCE: 0.30,
    SOURCE_CONTENT: 0.30,
    SOURCE_FAISS: 0.20,
    SOURCE_POPULARITY: 0.20,
}

HYBRID_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "item_id",
    "hybrid_score",
    "cooccurrence_rank_score",
    "content_rank_score",
    "faiss_rank_score",
    "popularity_rank_score",
    "recommendation_sources",
)


def empty_hybrid_candidates_df() -> pd.DataFrame:
    """Return an empty DataFrame with the exact hybrid candidate schema."""
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "hybrid_score": pd.Series(dtype="float64"),
            "cooccurrence_rank_score": pd.Series(dtype="float64"),
            "content_rank_score": pd.Series(dtype="float64"),
            "faiss_rank_score": pd.Series(dtype="float64"),
            "popularity_rank_score": pd.Series(dtype="float64"),
            "recommendation_sources": pd.Series(dtype="string"),
        }
    )


def _normalize_source_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    """Validate and normalize source weights to sum to 1.0."""
    raw_weights = dict(DEFAULT_HYBRID_WEIGHTS) if weights is None else dict(weights)

    unknown_keys = set(raw_weights.keys()) - set(ORDERED_SOURCES)
    if unknown_keys:
        raise ValueError(
            f"Unknown candidate source weights: {sorted(unknown_keys)}. "
            f"Allowed: {list(ORDERED_SOURCES)}."
        )

    # Fill omitted sources with 0.0 before validation
    complete_weights = {src: float(raw_weights.get(src, 0.0)) for src in ORDERED_SOURCES}
    validated = validate_non_negative_weights(complete_weights, name="source_weights")
    total = sum(validated.values())
    return {src: val / total for src, val in validated.items()}


def _compute_source_rank_scores(
    candidates_df: pd.DataFrame | None,
    source_name: str,
) -> dict[str, float]:
    """Deduplicate a single source's candidates and compute 1 / rank scores."""
    if candidates_df is None or candidates_df.empty:
        return {}

    required = {"item_id", "candidate_score"}
    missing = sorted(required - set(candidates_df.columns))
    if missing:
        raise ValueError(
            f"Source '{source_name}' candidates DataFrame is missing columns: {missing}."
        )

    working = candidates_df[["item_id", "candidate_score"]].copy()
    working["item_id"] = working["item_id"].astype(str)
    working["candidate_score"] = pd.to_numeric(working["candidate_score"], errors="raise").astype(float)

    # Keep highest score per item_id so duplicate rows from one source are never double-counted
    deduped = (
        working.sort_values(
            by=["candidate_score", "item_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .drop_duplicates(subset=["item_id"], keep="first")
        .reset_index(drop=True)
    )

    rank_scores: dict[str, float] = {}
    for rank_idx, item_id in enumerate(deduped["item_id"].tolist(), start=1):
        rank_scores[item_id] = 1.0 / float(rank_idx)
    return rank_scores


def fuse_candidates(
    user_id: str,
    source_candidates: Mapping[str, pd.DataFrame | None],
    *,
    weights: Mapping[str, float] | None = None,
    max_candidates: int = 20,
) -> pd.DataFrame:
    """Fuse candidate lists from multiple sources using weighted reciprocal rank scores.

    Args:
        user_id: Target user identifier.
        source_candidates: Mapping from source name (``cooccurrence``, ``content``,
            ``faiss``, ``popularity``) to candidate DataFrame (or None/empty).
        weights: Optional mapping of non-negative source weights (normalized to sum to 1).
        max_candidates: Maximum number of fused unique candidates to return.

    Returns:
        Deterministically sorted DataFrame with ``HYBRID_CANDIDATE_COLUMNS``.
    """
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")

    unknown_sources = set(source_candidates.keys()) - set(ORDERED_SOURCES)
    if unknown_sources:
        raise ValueError(
            f"Unknown candidate sources: {sorted(unknown_sources)}. "
            f"Allowed: {list(ORDERED_SOURCES)}."
        )

    norm_weights = _normalize_source_weights(weights)

    per_source_ranks: dict[str, dict[str, float]] = {
        src: _compute_source_rank_scores(source_candidates.get(src), src)
        for src in ORDERED_SOURCES
    }

    all_items: set[str] = set()
    for rank_map in per_source_ranks.values():
        all_items.update(rank_map.keys())

    if not all_items:
        return empty_hybrid_candidates_df()

    uid = str(user_id)
    rows: list[dict[str, object]] = []
    for item_id in all_items:
        cooc_r = per_source_ranks[SOURCE_COOCCURRENCE].get(item_id, 0.0)
        cont_r = per_source_ranks[SOURCE_CONTENT].get(item_id, 0.0)
        faiss_r = per_source_ranks[SOURCE_FAISS].get(item_id, 0.0)
        pop_r = per_source_ranks[SOURCE_POPULARITY].get(item_id, 0.0)

        hybrid = (
            norm_weights[SOURCE_COOCCURRENCE] * cooc_r
            + norm_weights[SOURCE_CONTENT] * cont_r
            + norm_weights[SOURCE_FAISS] * faiss_r
            + norm_weights[SOURCE_POPULARITY] * pop_r
        )

        contributing = [
            src for src in ORDERED_SOURCES if item_id in per_source_ranks[src]
        ]

        rows.append(
            {
                "user_id": uid,
                "item_id": item_id,
                "hybrid_score": round(hybrid, 6),
                "cooccurrence_rank_score": round(cooc_r, 6),
                "content_rank_score": round(cont_r, 6),
                "faiss_rank_score": round(faiss_r, 6),
                "popularity_rank_score": round(pop_r, 6),
                "recommendation_sources": ",".join(contributing),
            }
        )

    fused = (
        pd.DataFrame(rows, columns=list(HYBRID_CANDIDATE_COLUMNS))
        .sort_values(
            by=["hybrid_score", "item_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .head(max_candidates)
        .reset_index(drop=True)
    )
    return fused
