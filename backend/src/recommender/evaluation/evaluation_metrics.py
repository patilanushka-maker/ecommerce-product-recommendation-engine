"""Offline ranking, coverage, and category diversity metrics.

Metric definitions (for a single user and cutoff K >= 1):
    - Precision@K = |Rec_K ∩ Rel| / K
        Uses fixed denominator K even if fewer than K items are recommended so
        short lists cannot artificially inflate precision.
    - Recall@K = |Rec_K ∩ Rel| / |Rel| if |Rel| > 0 else 0.0
    - AP@K (used for MAP@K) = (1 / min(|Rel|, K)) * sum_{i=1..min(n, K)} Precision@i * rel_i
        if |Rel| > 0 else 0.0 (uses binary relevance).
    - NDCG@K = DCG@K / IDCG@K if IDCG@K > 0 else 0.0
        where DCG@K = sum_{i=1..min(n, K)} (2^{grade_i} - 1) / log2(i + 1)
        and IDCG@K uses the top-K highest ground-truth grades for the user.

Zero-relevant-user convention:
    Users with no relevant test-period items receive 0.0 for Precision@K,
    Recall@K, MAP@K, and NDCG@K so they never silently inflate any metric.
    Summary reports always present BOTH:
      1. ``all_evaluated_users`` (every evaluated user in the denominator)
      2. ``users_with_relevant_items`` (only users with >= 1 relevant test item)
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

import pandas as pd


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")


def sanitize_recommended_items(
    recommended_items: Sequence[str],
    *,
    valid_item_ids: Collection[str] | None = None,
) -> list[str]:
    """Deduplicate recommended item IDs (preserving order) and filter invalid items."""
    valid_set = {str(i) for i in valid_item_ids} if valid_item_ids is not None else None
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw_item in recommended_items:
        item_id = str(raw_item)
        if valid_set is not None and item_id not in valid_set:
            continue
        if item_id in seen:
            continue
        seen.add(item_id)
        cleaned.append(item_id)
    return cleaned


def precision_at_k(
    recommended_items: Sequence[str],
    relevant_items: Collection[str],
    k: int,
    *,
    valid_item_ids: Collection[str] | None = None,
) -> float:
    """Compute Precision@K with fixed denominator K."""
    _validate_k(k)
    cleaned = sanitize_recommended_items(recommended_items, valid_item_ids=valid_item_ids)[:k]
    if not cleaned or not relevant_items:
        return 0.0
    rel_set = {str(i) for i in relevant_items}
    hits = sum(1 for item_id in cleaned if item_id in rel_set)
    return float(hits / k)


def recall_at_k(
    recommended_items: Sequence[str],
    relevant_items: Collection[str],
    k: int,
    *,
    valid_item_ids: Collection[str] | None = None,
) -> float:
    """Compute Recall@K using |Rel| as denominator (0.0 when |Rel| == 0)."""
    _validate_k(k)
    rel_set = {str(i) for i in relevant_items}
    if not rel_set:
        return 0.0
    cleaned = sanitize_recommended_items(recommended_items, valid_item_ids=valid_item_ids)[:k]
    if not cleaned:
        return 0.0
    hits = sum(1 for item_id in cleaned if item_id in rel_set)
    return float(hits / len(rel_set))


def average_precision_at_k(
    recommended_items: Sequence[str],
    relevant_items: Collection[str],
    k: int,
    *,
    valid_item_ids: Collection[str] | None = None,
) -> float:
    """Compute Average Precision@K (binary relevance) for one user."""
    _validate_k(k)
    rel_set = {str(i) for i in relevant_items}
    if not rel_set:
        return 0.0
    cleaned = sanitize_recommended_items(recommended_items, valid_item_ids=valid_item_ids)[:k]
    if not cleaned:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank_idx, item_id in enumerate(cleaned, start=1):
        if item_id in rel_set:
            hits += 1
            precision_sum += hits / rank_idx

    denom = min(len(rel_set), k)
    return float(precision_sum / denom)


def ndcg_at_k(
    recommended_items: Sequence[str],
    graded_relevance_map: Mapping[str, int | float],
    k: int,
    *,
    valid_item_ids: Collection[str] | None = None,
) -> float:
    """Compute graded NDCG@K with exponential gain ``(2^rel - 1) / log2(rank + 1)``."""
    _validate_k(k)
    positive_grades = sorted(
        (float(g) for g in graded_relevance_map.values() if float(g) > 0.0),
        reverse=True,
    )
    if not positive_grades:
        return 0.0

    idcg = sum(
        (2.0 ** grade - 1.0) / math.log2(rank_idx + 1)
        for rank_idx, grade in enumerate(positive_grades[:k], start=1)
    )
    if idcg <= 0.0:
        return 0.0

    cleaned = sanitize_recommended_items(recommended_items, valid_item_ids=valid_item_ids)[:k]
    if not cleaned:
        return 0.0

    dcg = 0.0
    for rank_idx, item_id in enumerate(cleaned, start=1):
        grade = float(graded_relevance_map.get(item_id, 0.0))
        if grade > 0.0:
            dcg += (2.0 ** grade - 1.0) / math.log2(rank_idx + 1)

    return float(dcg / idcg)


def evaluate_user_recommendations(
    eval_user_ids: Sequence[str],
    recommendations_by_user: Mapping[str, Sequence[str]],
    binary_truth_by_user: Mapping[str, Collection[str]],
    graded_truth_by_user: Mapping[str, Mapping[str, int]],
    *,
    ks: Sequence[int] = (5, 10),
    valid_item_ids: Collection[str] | None = None,
    warm_user_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Evaluate per-user ranking metrics for every user in ``eval_user_ids``."""
    for k in ks:
        _validate_k(k)

    warm_set = {str(u) for u in warm_user_ids} if warm_user_ids is not None else set()
    rows: list[dict[str, object]] = []

    for raw_uid in eval_user_ids:
        uid = str(raw_uid)
        recs = recommendations_by_user.get(uid, ())
        cleaned_recs = sanitize_recommended_items(recs, valid_item_ids=valid_item_ids)
        rel_binary = set(binary_truth_by_user.get(uid, ()))
        rel_graded = dict(graded_truth_by_user.get(uid, {}))

        row: dict[str, object] = {
            "user_id": uid,
            "segment": "warm" if uid in warm_set else "cold_start",
            "relevant_item_count": len(rel_binary),
            "has_relevant_items": len(rel_binary) > 0,
            "recommended_count": len(cleaned_recs),
        }
        for k in ks:
            row[f"precision_at_{k}"] = precision_at_k(cleaned_recs, rel_binary, k)
            row[f"recall_at_{k}"] = recall_at_k(cleaned_recs, rel_binary, k)
            row[f"map_at_{k}"] = average_precision_at_k(cleaned_recs, rel_binary, k)
            row[f"ndcg_at_{k}"] = ndcg_at_k(cleaned_recs, rel_graded, k)
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_user_metrics(
    user_metrics_df: pd.DataFrame,
    *,
    ks: Sequence[int] = (5, 10),
) -> dict[str, dict[str, float | int]]:
    """Aggregate per-user metrics separately for all users and positive-bearing users."""
    def _agg(df: pd.DataFrame) -> dict[str, float | int]:
        n_total = int(len(df))
        n_pos = int(df["has_relevant_items"].sum()) if n_total > 0 else 0
        n_zero = n_total - n_pos
        summary: dict[str, float | int] = {
            "users_evaluated": n_total,
            "users_with_relevant_items": n_pos,
            "users_without_relevant_items": n_zero,
        }
        for k in ks:
            for metric in ("precision", "recall", "map", "ndcg"):
                col = f"{metric}_at_{k}"
                val = float(df[col].mean()) if n_total > 0 else 0.0
                summary[col] = round(val, 6)
        return summary

    pos_df = (
        user_metrics_df.loc[user_metrics_df["has_relevant_items"]]
        if not user_metrics_df.empty
        else user_metrics_df
    )
    return {
        "all_evaluated_users": _agg(user_metrics_df),
        "users_with_relevant_items": _agg(pos_df),
    }


def compute_catalogue_and_diversity_metrics(
    eval_user_ids: Sequence[str],
    recommendations_by_user: Mapping[str, Sequence[str]],
    items_df: pd.DataFrame,
    k: int,
) -> dict[str, float | int]:
    """Compute catalogue coverage and per-list category diversity at cutoff K.

    Definitions:
        - ``catalogue_coverage``: distinct recommended items across all users in
          top-K divided by total catalogue items.
        - ``avg_unique_recommended_items``: mean number of unique valid items
          recommended per user (up to K).
        - ``avg_represented_categories``: mean number of distinct non-empty
          categories present in each user's top-K list.
        - ``avg_category_diversity``: mean of ``(distinct categories / list length)``
          across evaluated users (0.0 for empty lists).
    """
    _validate_k(k)
    valid_items = set(items_df["item_id"].astype(str))
    total_catalogue = len(valid_items)
    item_to_cat = dict(
        zip(
            items_df["item_id"].astype(str),
            items_df["category"].fillna("").astype(str).str.strip(),
        )
    )

    all_recommended: set[str] = set()
    unique_counts: list[int] = []
    cat_counts: list[int] = []
    diversity_ratios: list[float] = []

    for raw_uid in eval_user_ids:
        uid = str(raw_uid)
        cleaned = sanitize_recommended_items(
            recommendations_by_user.get(uid, ()),
            valid_item_ids=valid_items,
        )[:k]
        all_recommended.update(cleaned)
        unique_counts.append(len(cleaned))
        cats = {item_to_cat.get(item_id, "") for item_id in cleaned if item_to_cat.get(item_id, "")}
        cat_counts.append(len(cats))
        diversity_ratios.append(len(cats) / len(cleaned) if cleaned else 0.0)

    n_users = len(eval_user_ids)
    coverage = (len(all_recommended) / total_catalogue) if total_catalogue > 0 else 0.0
    return {
        "k": k,
        "catalogue_size": total_catalogue,
        "distinct_recommended_items": len(all_recommended),
        "catalogue_coverage": round(float(coverage), 6),
        "avg_unique_recommended_items": round(float(sum(unique_counts) / n_users), 6) if n_users else 0.0,
        "avg_represented_categories": round(float(sum(cat_counts) / n_users), 6) if n_users else 0.0,
        "avg_category_diversity": round(float(sum(diversity_ratios) / n_users), 6) if n_users else 0.0,
    }
