"""Co-occurrence candidate generation for a single user.

Given a user's training interaction history and the precomputed item-item
co-occurrence table, each unseen neighbor product receives a weighted score:

    candidate_score(target) = sum(source_interaction_strength * similarity(source, target))

Products already present in the user's training history are excluded so the
user discovers new items. Results are sorted deterministically by descending
``candidate_score`` and ascending ``item_id``.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

CANDIDATE_COLUMNS: tuple[str, ...] = ("user_id", "item_id", "candidate_score")


def _empty_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "candidate_score": pd.Series(dtype="float64"),
        }
    )


def generate_cooccurrence_candidates(
    user_id: str,
    train_interactions_df: pd.DataFrame,
    cooccurrence_df: pd.DataFrame,
    *,
    max_candidates: int = 20,
) -> pd.DataFrame:
    """Generate top-N unseen product candidates for ``user_id`` via item co-occurrence.

    Args:
        user_id: Target user identifier.
        train_interactions_df: Training interaction features containing ``user_id``,
            ``item_id``, and ``interaction_strength``.
        cooccurrence_df: Item-item co-occurrence table containing ``item_id``,
            ``related_item_id``, and ``similarity_score``.
        max_candidates: Maximum number of candidate products to return.

    Returns:
        DataFrame with columns ``user_id``, ``item_id``, ``candidate_score``.
    """
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")

    required_interactions = {"user_id", "item_id", "interaction_strength"}
    missing_inter = sorted(required_interactions - set(train_interactions_df.columns))
    if missing_inter:
        raise ValueError(f"train_interactions_df is missing required columns: {missing_inter}.")

    required_cooc = {"item_id", "related_item_id", "similarity_score"}
    missing_cooc = sorted(required_cooc - set(cooccurrence_df.columns))
    if missing_cooc:
        raise ValueError(f"cooccurrence_df is missing required columns: {missing_cooc}.")

    if train_interactions_df.empty or cooccurrence_df.empty:
        return _empty_candidates_df()

    # 1. Extract the target user's training history
    uid = str(user_id)
    user_history = train_interactions_df.loc[
        train_interactions_df["user_id"].astype(str) == uid
    ]
    if user_history.empty:
        return _empty_candidates_df()

    # Aggregate strength per source item in case raw/unaggregated rows were passed
    source_strengths: dict[str, float] = defaultdict(float)
    for item_id, strength in zip(
        user_history["item_id"].astype(str),
        user_history["interaction_strength"].astype(float),
    ):
        source_strengths[item_id] += strength

    seen_items = set(source_strengths.keys())

    # 2. Look up neighbors of the user's source items
    matching_neighbors = cooccurrence_df.loc[
        cooccurrence_df["item_id"].astype(str).isin(seen_items)
    ]
    if matching_neighbors.empty:
        return _empty_candidates_df()

    # 3. Accumulate weighted candidate scores (hash map prevents duplicate candidates)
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
        return _empty_candidates_df()

    # 4. Sort deterministically: descending score, then ascending item_id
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
    return pd.DataFrame(rows, columns=list(CANDIDATE_COLUMNS))
