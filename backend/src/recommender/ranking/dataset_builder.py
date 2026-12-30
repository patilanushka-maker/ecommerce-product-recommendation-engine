"""Leakage-safe ranking dataset builder combining candidates, historical features, and future labels."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from recommender.candidates.cooccurrence import build_item_cooccurrence
from recommender.candidates.faiss_index import FaissIndexBundle
from recommender.candidates.hybrid_candidate_generator import generate_hybrid_candidates
from recommender.candidates.popularity import compute_product_popularity
from recommender.features.interaction_features import build_interaction_features
from recommender.ranking.feature_validator import LABEL_COLUMN, validate_ranking_dataset
from recommender.ranking.labels import assign_relevance_labels
from recommender.ranking.ranking_features import (
    IDENTIFIER_COLUMNS,
    RANKING_FEATURE_COLUMNS,
    build_ranking_features,
)


def split_events_two_way_chronological(
    events_df: pd.DataFrame,
    *,
    history_ratio: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split an event DataFrame chronologically into an earlier history window and a later label window.

    Places the boundary strictly *between* distinct timestamps so rows sharing
    the same timestamp stay together and ``max(history.ts) < min(label.ts)``.
    """
    if not (0.0 < history_ratio < 1.0):
        raise ValueError(f"history_ratio must be in (0, 1), got {history_ratio}.")
    if events_df.empty or "ts" not in events_df.columns:
        raise ValueError("events_df must be non-empty and contain a 'ts' column.")

    parsed_ts = pd.to_datetime(events_df["ts"], errors="coerce", utc=True)
    if parsed_ts.isna().any():
        raise ValueError("events_df contains missing or invalid timestamps.")

    working = events_df.copy()
    working["_parsed_ts"] = parsed_ts
    sort_cols = ["_parsed_ts"] + [
        c for c in ("user_id", "item_id", "event") if c in working.columns
    ]
    working = working.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    ts_counts = working.groupby("_parsed_ts", sort=True).size()
    unique_ts = ts_counts.index.to_list()
    if len(unique_ts) < 2:
        raise ValueError(
            "Two-way chronological split requires at least 2 distinct timestamps."
        )

    cum_counts = ts_counts.cumsum().to_list()
    target = len(working) * history_ratio
    cutoff_idx = min(
        range(0, len(unique_ts) - 1),
        key=lambda idx: abs(cum_counts[idx] - target),
    )
    cutoff_ts = unique_ts[cutoff_idx]

    history_df = (
        working.loc[working["_parsed_ts"] <= cutoff_ts]
        .drop(columns=["_parsed_ts"])
        .reset_index(drop=True)
    )
    label_df = (
        working.loc[working["_parsed_ts"] > cutoff_ts]
        .drop(columns=["_parsed_ts"])
        .reset_index(drop=True)
    )
    return history_df, label_df, cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_ranking_dataset(
    history_events_df: pd.DataFrame,
    label_events_df: pd.DataFrame,
    items_df: pd.DataFrame,
    *,
    content_similarity_df: pd.DataFrame | None = None,
    faiss_bundle: FaissIndexBundle | None = None,
    weights: Mapping[str, float] | None = None,
    max_candidates_per_user: int = 20,
    per_source_limit: int = 30,
    cooccurrence_max_neighbors: int = 20,
    dataset_name: str = "ranking_dataset",
) -> pd.DataFrame:
    """Build a leakage-safe, user-grouped ranking dataset from historical and future windows.

    All candidate generators and features are built strictly from
    ``history_events_df``. ``label_events_df`` is used exclusively for selecting
    target query users and assigning graded relevance labels (0–3).
    """
    if history_events_df.empty:
        raise ValueError(f"{dataset_name}: history_events_df must not be empty.")
    if label_events_df.empty:
        raise ValueError(f"{dataset_name}: label_events_df must not be empty.")

    # Enforce strict temporal separation: history strictly before labels
    hist_ts = pd.to_datetime(history_events_df["ts"], errors="coerce", utc=True)
    label_ts = pd.to_datetime(label_events_df["ts"], errors="coerce", utc=True)
    if hist_ts.isna().any() or label_ts.isna().any():
        raise ValueError(f"{dataset_name}: invalid timestamps detected.")
    if hist_ts.max() >= label_ts.min():
        raise ValueError(
            f"{dataset_name}: temporal leakage detected "
            f"(max history ts={hist_ts.max()} >= min label ts={label_ts.min()})."
        )

    # 1. Build historical-only retrieval structures (zero future data!)
    history_interactions = build_interaction_features(history_events_df)
    history_cooc = build_item_cooccurrence(
        history_interactions, max_neighbors=cooccurrence_max_neighbors
    )
    history_popularity = compute_product_popularity(items_df, history_events_df)

    # 2. Generate candidates for every unique user appearing in the label window
    target_users = sorted(label_events_df["user_id"].astype(str).unique().tolist())
    candidate_frames: list[pd.DataFrame] = []
    for uid in target_users:
        user_cands = generate_hybrid_candidates(
            uid,
            train_interactions_df=history_interactions,
            cooccurrence_df=history_cooc,
            content_similarity_df=content_similarity_df,
            faiss_bundle=faiss_bundle,
            popularity_df=history_popularity,
            weights=weights,
            max_candidates=max_candidates_per_user,
            per_source_limit=per_source_limit,
        )
        if not user_cands.empty:
            candidate_frames.append(user_cands)

    if not candidate_frames:
        raise ValueError(f"{dataset_name}: no candidates were generated for target users.")

    all_candidates = pd.concat(candidate_frames, ignore_index=True)

    # 3. Build ranking features strictly from history_events_df
    features_df = build_ranking_features(
        all_candidates,
        history_events_df,
        items_df,
        popularity_df=history_popularity,
    )

    # 4. Attach graded relevance labels strictly from label_events_df
    labeled_df = assign_relevance_labels(features_df, label_events_df)

    # 5. Deterministic user-grouped ordering (ready for LambdaMART group construction)
    ordered_cols = list(IDENTIFIER_COLUMNS) + list(RANKING_FEATURE_COLUMNS) + [LABEL_COLUMN]
    final_df = (
        labeled_df[ordered_cols]
        .sort_values(
            by=["user_id", "hybrid_score", "item_id"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    # 6. Validate final dataset before returning
    validate_ranking_dataset(final_df, dataset_name=dataset_name).raise_if_invalid()
    return final_df
