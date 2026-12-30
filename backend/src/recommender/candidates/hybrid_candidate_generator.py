"""Hybrid candidate generator orchestrating all four Phase 6–9 candidate sources.

Sources combined:
    1. Item-item co-occurrence (Phase 6)
    2. TF-IDF content similarity (Phase 7)
    3. FAISS dense vector retrieval via user-history adapter (Phase 8)
    4. Category / global popularity fallback (Phase 9)

For cold-start or unknown users (no training history), co-occurrence, content,
and FAISS return empty lists (never inventing preferences), and popularity
automatically provides deterministic global fallback candidates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from recommender.candidates.candidate_fusion import (
    HYBRID_CANDIDATE_COLUMNS,
    SOURCE_CONTENT,
    SOURCE_COOCCURRENCE,
    SOURCE_FAISS,
    SOURCE_POPULARITY,
    empty_hybrid_candidates_df,
    fuse_candidates,
)
from recommender.candidates.candidate_generator import generate_cooccurrence_candidates
from recommender.candidates.content_candidate_generator import generate_content_candidates
from recommender.candidates.faiss_candidate_retrieval import retrieve_similar_products
from recommender.candidates.faiss_index import FaissIndexBundle
from recommender.candidates.popularity_candidate_generator import (
    generate_popularity_candidates,
)


@dataclass(frozen=True)
class HybridCandidateResult:
    """Fused hybrid candidates plus per-source candidate counts for inspection."""

    candidates: pd.DataFrame
    source_counts: dict[str, int]


def generate_faiss_user_candidates(
    user_id: str,
    train_interactions_df: pd.DataFrame | None,
    faiss_bundle: FaissIndexBundle | None,
    *,
    max_candidates: int = 30,
    neighbors_per_item: int = 20,
) -> pd.DataFrame:
    """User-level adapter over product-to-product FAISS retrieval.

    Uses the user's training interactions to query FAISS for similar products,
    weighting each neighbour by ``interaction_strength * similarity_score``,
    excluding seen items, and deduplicating results.

    Returns an empty DataFrame for cold-start/unknown users (never invents preferences).
    """
    empty = pd.DataFrame(columns=["user_id", "item_id", "candidate_score"])
    if (
        faiss_bundle is None
        or train_interactions_df is None
        or train_interactions_df.empty
        or max_candidates < 1
    ):
        return empty

    uid = str(user_id)
    user_history = train_interactions_df.loc[
        train_interactions_df["user_id"].astype(str) == uid
    ]
    if user_history.empty:
        return empty

    source_strengths: dict[str, float] = defaultdict(float)
    for item_id, strength in zip(
        user_history["item_id"].astype(str),
        user_history["interaction_strength"].astype(float),
    ):
        source_strengths[item_id] += strength

    seen_items = set(source_strengths.keys())
    scores: dict[str, float] = defaultdict(float)

    for src_item, strength in source_strengths.items():
        neighbors_df = retrieve_similar_products(
            src_item, faiss_bundle, top_k=neighbors_per_item
        )
        if neighbors_df.empty:
            continue
        for neighbor_id, sim_score in zip(
            neighbors_df["item_id"].astype(str),
            neighbors_df["similarity_score"].astype(float),
        ):
            if neighbor_id in seen_items:
                continue
            scores[neighbor_id] += strength * sim_score

    if not scores:
        return empty

    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:max_candidates]
    return pd.DataFrame(
        [
            {"user_id": uid, "item_id": item_id, "candidate_score": round(score, 6)}
            for item_id, score in ranked
        ],
        columns=["user_id", "item_id", "candidate_score"],
    )


def _filter_seen_items(
    candidates_df: pd.DataFrame | None,
    seen_items: set[str],
) -> pd.DataFrame | None:
    if candidates_df is None or candidates_df.empty or not seen_items:
        return candidates_df
    return candidates_df.loc[
        ~candidates_df["item_id"].astype(str).isin(seen_items)
    ].reset_index(drop=True)


def generate_hybrid_candidates_with_diagnostics(
    user_id: str,
    *,
    train_interactions_df: pd.DataFrame | None = None,
    cooccurrence_df: pd.DataFrame | None = None,
    content_similarity_df: pd.DataFrame | None = None,
    faiss_bundle: FaissIndexBundle | None = None,
    popularity_df: pd.DataFrame | None = None,
    weights: Mapping[str, float] | None = None,
    max_candidates: int = 20,
    per_source_limit: int = 30,
) -> HybridCandidateResult:
    """Generate unified hybrid candidates from all available sources with diagnostics."""
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")

    uid = str(user_id)
    interactions = (
        train_interactions_df
        if train_interactions_df is not None
        else pd.DataFrame(columns=["user_id", "item_id", "interaction_strength"])
    )

    seen_items: set[str] = set()
    if not interactions.empty and {"user_id", "item_id"}.issubset(interactions.columns):
        seen_items = set(
            interactions.loc[interactions["user_id"].astype(str) == uid, "item_id"].astype(str)
        )

    # 1. Co-occurrence candidates (Phase 6)
    cooc_cands: pd.DataFrame | None = None
    if cooccurrence_df is not None and not cooccurrence_df.empty and not interactions.empty:
        cooc_cands = generate_cooccurrence_candidates(
            uid, interactions, cooccurrence_df, max_candidates=per_source_limit
        )

    # 2. TF-IDF content candidates (Phase 7)
    content_cands: pd.DataFrame | None = None
    if (
        content_similarity_df is not None
        and not content_similarity_df.empty
        and not interactions.empty
    ):
        content_cands = generate_content_candidates(
            uid, interactions, content_similarity_df, max_candidates=per_source_limit
        )

    # 3. FAISS user-history adapter candidates (Phase 8)
    faiss_cands = generate_faiss_user_candidates(
        uid,
        interactions,
        faiss_bundle,
        max_candidates=per_source_limit,
    )

    # 4. Popularity fallback candidates (Phase 9)
    pop_cands: pd.DataFrame | None = None
    if popularity_df is not None and not popularity_df.empty:
        pop_cands = generate_popularity_candidates(
            uid, popularity_df, interactions, max_candidates=per_source_limit
        )

    source_map: dict[str, pd.DataFrame | None] = {
        SOURCE_COOCCURRENCE: _filter_seen_items(cooc_cands, seen_items),
        SOURCE_CONTENT: _filter_seen_items(content_cands, seen_items),
        SOURCE_FAISS: _filter_seen_items(faiss_cands, seen_items),
        SOURCE_POPULARITY: _filter_seen_items(pop_cands, seen_items),
    }

    source_counts = {
        src: (0 if df is None else int(len(df)))
        for src, df in source_map.items()
    }

    if all(count == 0 for count in source_counts.values()):
        return HybridCandidateResult(
            candidates=empty_hybrid_candidates_df(),
            source_counts=source_counts,
        )

    fused = fuse_candidates(
        uid,
        source_map,
        weights=weights,
        max_candidates=max_candidates,
    )
    return HybridCandidateResult(
        candidates=fused[list(HYBRID_CANDIDATE_COLUMNS)],
        source_counts=source_counts,
    )


def generate_hybrid_candidates(
    user_id: str,
    *,
    train_interactions_df: pd.DataFrame | None = None,
    cooccurrence_df: pd.DataFrame | None = None,
    content_similarity_df: pd.DataFrame | None = None,
    faiss_bundle: FaissIndexBundle | None = None,
    popularity_df: pd.DataFrame | None = None,
    weights: Mapping[str, float] | None = None,
    max_candidates: int = 20,
    per_source_limit: int = 30,
) -> pd.DataFrame:
    """Generate a single unified hybrid candidate DataFrame for ``user_id``."""
    return generate_hybrid_candidates_with_diagnostics(
        user_id,
        train_interactions_df=train_interactions_df,
        cooccurrence_df=cooccurrence_df,
        content_similarity_df=content_similarity_df,
        faiss_bundle=faiss_bundle,
        popularity_df=popularity_df,
        weights=weights,
        max_candidates=max_candidates,
        per_source_limit=per_source_limit,
    ).candidates
