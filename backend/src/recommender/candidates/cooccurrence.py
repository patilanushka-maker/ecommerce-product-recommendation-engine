"""Item-item co-occurrence similarity built strictly from training interactions.

How it works (with a small example):
    Suppose training interactions show:
    - U1 interacted with {A, B, C}
    - U2 interacted with {A, B}
    - U3 interacted with {A, C}

    Unique user counts per product:
    - users(A) = 3, users(B) = 2, users(C) = 2

    Co-occurrence counts (users who interacted with both):
    - cooc(A, B) = 2  -> similarity(A, B) = 2 / sqrt(3 * 2) = 0.8165
    - cooc(A, C) = 2  -> similarity(A, C) = 2 / sqrt(3 * 2) = 0.8165
    - cooc(B, C) = 1  -> similarity(B, C) = 1 / sqrt(2 * 2) = 0.5000

Safeguards:
    - Processes one user's unique product set at a time (no dense matrix).
    - Never creates self-similarity (item_id != related_item_id).
    - Retains only the top ``max_neighbors`` related items per product.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from recommender.utils.paths import ensure_directory

COOCCURRENCE_COLUMNS: tuple[str, ...] = (
    "item_id",
    "related_item_id",
    "cooccurrence_count",
    "similarity_score",
)


def _empty_cooccurrence_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": pd.Series(dtype="string"),
            "related_item_id": pd.Series(dtype="string"),
            "cooccurrence_count": pd.Series(dtype="int64"),
            "similarity_score": pd.Series(dtype="float64"),
        }
    )


def build_item_cooccurrence(
    train_interactions_df: pd.DataFrame,
    *,
    max_neighbors: int = 20,
) -> pd.DataFrame:
    """Build normalized item-item co-occurrence relationships from training data only.

    Args:
        train_interactions_df: Training interaction table with ``user_id`` and ``item_id``.
        max_neighbors: Maximum number of top related items kept per product.

    Returns:
        DataFrame with columns:
        ``item_id``, ``related_item_id``, ``cooccurrence_count``, ``similarity_score``.
    """
    if max_neighbors < 1:
        raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}.")

    required = {"user_id", "item_id"}
    missing = sorted(required - set(train_interactions_df.columns))
    if missing:
        raise ValueError(f"train_interactions_df is missing required columns: {missing}.")

    if train_interactions_df.empty:
        return _empty_cooccurrence_df()

    # 1. Group unique products per user (avoids double-counting repeated views)
    user_to_items: dict[str, set[str]] = defaultdict(set)
    for user_id, item_id in zip(
        train_interactions_df["user_id"].astype(str),
        train_interactions_df["item_id"].astype(str),
    ):
        user_to_items[user_id].add(item_id)

    # 2. Count unique users per item and sparse pairwise co-occurrence counts
    item_user_counts: Counter[str] = Counter()
    pair_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for items_set in user_to_items.values():
        unique_items = sorted(items_set)
        for item in unique_items:
            item_user_counts[item] += 1

        # Iterate over distinct item pairs (never creates self-similarity)
        for item_a, item_b in combinations(unique_items, 2):
            pair_counts[item_a][item_b] += 1
            pair_counts[item_b][item_a] += 1

    if not pair_counts:
        return _empty_cooccurrence_df()

    # 3. Compute cosine-style normalized similarity and keep top max_neighbors per item
    rows: list[dict[str, object]] = []
    for item_id in sorted(pair_counts.keys()):
        neighbors = pair_counts[item_id]
        count_a = item_user_counts[item_id]

        scored_neighbors: list[tuple[float, int, str]] = []
        for related_id, cooc_count in neighbors.items():
            count_b = item_user_counts[related_id]
            raw_sim = cooc_count / math.sqrt(count_a * count_b)
            # Clamp to [0.0, 1.0] to protect against floating-point rounding
            similarity = min(1.0, max(0.0, raw_sim))
            scored_neighbors.append((similarity, int(cooc_count), related_id))

        # Deterministic top-N selection: highest similarity, highest count, then item_id ascending
        top_neighbors = heapq.nsmallest(
            max_neighbors,
            scored_neighbors,
            key=lambda entry: (-entry[0], -entry[1], entry[2]),
        )

        for similarity, cooc_count, related_id in top_neighbors:
            rows.append(
                {
                    "item_id": item_id,
                    "related_item_id": related_id,
                    "cooccurrence_count": cooc_count,
                    "similarity_score": round(similarity, 6),
                }
            )

    result = pd.DataFrame(rows, columns=list(COOCCURRENCE_COLUMNS))
    result["cooccurrence_count"] = result["cooccurrence_count"].astype(int)
    result["similarity_score"] = result["similarity_score"].astype(float)
    return result


def save_item_cooccurrence(cooccurrence_df: pd.DataFrame, output_path: Path | str) -> Path:
    """Persist item-item co-occurrence table as Parquet."""
    path = Path(output_path)
    ensure_directory(path.parent)
    cooccurrence_df.to_parquet(path, index=False)
    return path


def load_item_cooccurrence(file_path: Path | str) -> pd.DataFrame:
    """Load item-item co-occurrence Parquet artifact."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Co-occurrence artifact not found: '{path}'.")
    return pd.read_parquet(path)
