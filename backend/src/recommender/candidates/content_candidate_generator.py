"""Content-based candidate generation for a single user using TF-IDF similarities.

Scores unseen neighbor products via weighted sum over the user's training history:

    CandidateScore(B) = sum(InteractionStrength(User, A) * Similarity(A, B))

Excludes previously interacted items, avoids duplicates, and sorts deterministically
by descending ``candidate_score`` and ascending ``item_id``.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

CONTENT_CANDIDATE_COLUMNS: tuple[str, ...] = ("user_id", "item_id", "candidate_score")


def _empty_content_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "candidate_score": pd.Series(dtype="float64"),
        }
    )


def generate_content_candidates(
    user_id: str,
    train_interactions_df: pd.DataFrame,
    content_similarity_df: pd.DataFrame,
    *,
    max_candidates: int = 20,
) -> pd.DataFrame:
    """Generate top-N unseen content-based candidates for ``user_id``.

    Args:
        user_id: Target user identifier.
        train_interactions_df: Training interactions with ``user_id``, ``item_id``,
            and ``interaction_strength``.
        content_similarity_df: Item content similarity table with ``item_id``,
            ``related_item_id``, and ``similarity_score``.
        max_candidates: Maximum number of candidates to return.

    Returns:
        DataFrame with columns ``user_id``, ``item_id``, ``candidate_score``.
    """
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")

    required_inter = {"user_id", "item_id", "interaction_strength"}
    missing_inter = sorted(required_inter - set(train_interactions_df.columns))
    if missing_inter:
        raise ValueError(f"train_interactions_df is missing required columns: {missing_inter}.")

    required_sim = {"item_id", "related_item_id", "similarity_score"}
    missing_sim = sorted(required_sim - set(content_similarity_df.columns))
    if missing_sim:
        raise ValueError(f"content_similarity_df is missing required columns: {missing_sim}.")

    if train_interactions_df.empty or content_similarity_df.empty:
        return _empty_content_candidates_df()

    uid = str(user_id)
    user_history = train_interactions_df.loc[
        train_interactions_df["user_id"].astype(str) == uid
    ]
    if user_history.empty:
        return _empty_content_candidates_df()

    source_strengths: dict[str, float] = defaultdict(float)
    for item_id, strength in zip(
        user_history["item_id"].astype(str),
        user_history["interaction_strength"].astype(float),
    ):
        source_strengths[item_id] += strength

    seen_items = set(source_strengths.keys())

    matching_neighbors = content_similarity_df.loc[
        content_similarity_df["item_id"].astype(str).isin(seen_items)
    ]
    if matching_neighbors.empty:
        return _empty_content_candidates_df()

    candidate_scores: dict[str, float] = defaultdict(float)
    for src_item, related_item, sim_score in zip(
        matching_neighbors["item_id"].astype(str),
        matching_neighbors["related_item_id"].astype(str),
        matching_neighbors["similarity_score"].astype(float),
    ):
        if related_item in seen_items:
            continue
        candidate_scores[related_item] += source_strengths[src_item] * sim_score

    if not candidate_scores:
        return _empty_content_candidates_df()

    ranked = sorted(
        candidate_scores.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )[:max_candidates]

    rows = [
        {
            "user_id": uid,
            "item_id": item_id,
            "candidate_score": round(float(score), 6),
        }
        for item_id, score in ranked
    ]
    return pd.DataFrame(rows, columns=list(CONTENT_CANDIDATE_COLUMNS))
