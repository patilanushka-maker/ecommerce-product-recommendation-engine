"""Recommendation post-processing: filtering, deduplication, diversity, top-N, and fallback.

Processing sequence:
    1. Validate inputs, schemas, scores, top-N, and category-diversity limits.
    2. Filter out invalid product IDs not present in the supplied catalogue.
    3. Filter out products the user has already interacted with (from supplied history).
    4. Sort deterministically by descending ``ranking_score`` and ascending ``item_id``,
       removing duplicates while keeping the highest-scoring occurrence.
    5. Apply category diversity (at most ``max_per_category`` items per category)
       while preserving ranked order and handling missing categories safely.
    6. If fewer than ``top_n`` items remain, backfill using the existing Phase 9
       popularity fallback generator (excluding seen and already-selected items,
       and respecting category diversity).

Never modifies input DataFrames, never invents catalogue fields or explanations,
and never accesses test-period data.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recommender.candidates.popularity_candidate_generator import (
    generate_popularity_candidates,
)
from recommender.utils.validation import validate_int_range

POSTPROCESSED_COLUMNS: tuple[str, ...] = (
    "user_id",
    "item_id",
    "ranking_score",
    "fallback_score",
    "score_type",
    "title",
    "category",
    "brand",
    "price",
    "recommendation_sources",
)

SCORE_TYPE_LIGHTGBM = "lightgbm"
SCORE_TYPE_POPULARITY = "popularity"

REQUIRED_CATALOG_COLUMNS: tuple[str, ...] = (
    "item_id",
    "title",
    "category",
    "brand",
    "price",
)


@dataclass(frozen=True)
class PostprocessingConfig:
    """Configuration for recommendation post-processing constraints."""

    top_n: int = 10
    max_per_category: int | None = 3

    def __post_init__(self) -> None:
        validate_int_range(self.top_n, "top_n", min_value=1)
        if self.max_per_category is not None:
            validate_int_range(self.max_per_category, "max_per_category", min_value=1)


def empty_postprocessed_df() -> pd.DataFrame:
    """Return an empty DataFrame with the exact post-processed output schema."""
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "ranking_score": pd.Series(dtype="float64"),
            "fallback_score": pd.Series(dtype="float64"),
            "score_type": pd.Series(dtype="string"),
            "title": pd.Series(dtype="string"),
            "category": pd.Series(dtype="string"),
            "brand": pd.Series(dtype="string"),
            "price": pd.Series(dtype="float64"),
            "recommendation_sources": pd.Series(dtype="string"),
        }
    )


def _normalize_category_key(value: object) -> str | None:
    """Return a clean category key for diversity counting, or None if missing."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _extract_seen_items(
    user_id: str,
    train_interactions_df: pd.DataFrame | None,
) -> set[str]:
    """Collect the set of product IDs previously interacted with by ``user_id``."""
    if train_interactions_df is None or train_interactions_df.empty:
        return set()
    if not {"user_id", "item_id"}.issubset(train_interactions_df.columns):
        raise ValueError(
            "train_interactions_df must contain 'user_id' and 'item_id' columns."
        )
    mask = train_interactions_df["user_id"].astype(str) == user_id
    return set(train_interactions_df.loc[mask, "item_id"].astype(str))


def postprocess_recommendations(
    user_id: str,
    ranked_candidates_df: pd.DataFrame | None,
    items_df: pd.DataFrame,
    *,
    train_interactions_df: pd.DataFrame | None = None,
    popularity_df: pd.DataFrame | None = None,
    top_n: int = 10,
    max_per_category: int | None = 3,
    score_column: str = "ranking_score",
) -> pd.DataFrame:
    """Apply filtering, deduplication, category diversity, top-N, and popularity fallback.

    Args:
        user_id: Target user identifier.
        ranked_candidates_df: Ranked candidates DataFrame containing ``item_id``
            and ``ranking_score`` (plus optional ``user_id`` and ``recommendation_sources``).
        items_df: Product catalogue containing ``item_id``, ``title``, ``category``,
            ``brand``, and ``price``.
        train_interactions_df: Optional historical interactions used to exclude seen items
            and guide category popularity fallback.
        popularity_df: Optional precomputed training-period popularity table used
            for fallback when fewer than ``top_n`` ranked candidates qualify.
        top_n: Maximum number of final recommendations to return (must be >= 1).
        max_per_category: Optional maximum items allowed per category (must be >= 1).
        score_column: Name of the model prediction score column (default ``"ranking_score"``).

    Returns:
        Deterministically ordered DataFrame with ``POSTPROCESSED_COLUMNS``.
    """
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")
    config = PostprocessingConfig(top_n=top_n, max_per_category=max_per_category)

    # Validate catalogue schema and uniqueness
    missing_cat_cols = [c for c in REQUIRED_CATALOG_COLUMNS if c not in items_df.columns]
    if missing_cat_cols:
        raise ValueError(f"items_df is missing required columns: {missing_cat_cols}.")
    if items_df.empty:
        return empty_postprocessed_df()

    catalog = items_df[list(REQUIRED_CATALOG_COLUMNS)].copy()
    catalog["item_id"] = catalog["item_id"].astype(str)
    if catalog["item_id"].duplicated().any():
        raise ValueError("items_df contains duplicate item_id records.")

    catalog_lookup = catalog.set_index("item_id").to_dict(orient="index")
    valid_catalog_ids = set(catalog_lookup.keys())

    uid = str(user_id)
    seen_items = _extract_seen_items(uid, train_interactions_df)

    # Prepare and validate ranked candidates if supplied
    cleaned_ranked = pd.DataFrame()
    if ranked_candidates_df is not None and not ranked_candidates_df.empty:
        required_cand_cols = {"item_id", score_column}
        missing_cand_cols = sorted(required_cand_cols - set(ranked_candidates_df.columns))
        if missing_cand_cols:
            raise ValueError(
                f"ranked_candidates_df is missing required columns: {missing_cand_cols}."
            )

        working = ranked_candidates_df.copy()
        if "user_id" in working.columns:
            working = working.loc[working["user_id"].astype(str) == uid].copy()

        if not working.empty:
            if not pd.api.types.is_numeric_dtype(working[score_column]):
                raise ValueError(
                    f"Score column '{score_column}' must be numeric, got '{working[score_column].dtype}'."
                )
            scores_arr = working[score_column].to_numpy(dtype=float, copy=False)
            if np.isnan(scores_arr).any() or np.isinf(scores_arr).any():
                raise ValueError(
                    f"Score column '{score_column}' contains missing (NaN) or infinite values."
                )

            working["item_id"] = working["item_id"].astype(str)
            # Filter out invalid catalogue items and previously interacted items
            working = working.loc[
                working["item_id"].isin(valid_catalog_ids)
                & (~working["item_id"].isin(seen_items))
            ].copy()

            if not working.empty:
                # Deterministic sort: descending ranking_score, ascending item_id
                # Then drop duplicates keeping the highest-scoring occurrence
                cleaned_ranked = (
                    working.sort_values(
                        by=[score_column, "item_id"],
                        ascending=[False, True],
                        kind="mergesort",
                    )
                    .drop_duplicates(subset=["item_id"], keep="first")
                    .reset_index(drop=True)
                )

    selected_rows: list[dict[str, object]] = []
    selected_ids: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)

    def _try_select(
        item_id: str,
        *,
        ranking_score: float,
        fallback_score: float,
        score_type: str,
        sources_label: str,
    ) -> bool:
        if item_id in selected_ids or item_id in seen_items or item_id not in catalog_lookup:
            return False
        meta = catalog_lookup[item_id]
        cat_key = _normalize_category_key(meta["category"])
        if (
            config.max_per_category is not None
            and cat_key is not None
            and category_counts[cat_key] >= config.max_per_category
        ):
            return False

        selected_ids.add(item_id)
        if cat_key is not None:
            category_counts[cat_key] += 1

        selected_rows.append(
            {
                "user_id": uid,
                "item_id": item_id,
                "ranking_score": ranking_score,
                "fallback_score": fallback_score,
                "score_type": score_type,
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": float(meta["price"]),
                "recommendation_sources": sources_label,
            }
        )
        return True

    # Pass 1: Select from primary LightGBM-ranked candidates in deterministic order
    if not cleaned_ranked.empty:
        has_sources = "recommendation_sources" in cleaned_ranked.columns
        for row in cleaned_ranked.itertuples(index=False):
            if len(selected_rows) >= config.top_n:
                break
            src_val = ""
            if has_sources:
                raw_src = getattr(row, "recommendation_sources")
                src_val = "" if (raw_src is None or pd.isna(raw_src)) else str(raw_src)
            _try_select(
                item_id=str(getattr(row, "item_id")),
                ranking_score=float(getattr(row, score_column)),
                fallback_score=float("nan"),
                score_type=SCORE_TYPE_LIGHTGBM,
                sources_label=src_val,
            )

    # Pass 2: Popularity fallback if fewer than top_n candidates qualified
    # Raw popularity scores are stored in `fallback_score`; `ranking_score` stays NaN.
    if (
        len(selected_rows) < config.top_n
        and popularity_df is not None
        and not popularity_df.empty
    ):
        fallback_df = generate_popularity_candidates(
            uid,
            popularity_df,
            train_interactions_df,
            max_candidates=len(popularity_df),
        )
        for row in fallback_df.itertuples(index=False):
            if len(selected_rows) >= config.top_n:
                break
            _try_select(
                item_id=str(row.item_id),
                ranking_score=float("nan"),
                fallback_score=float(row.candidate_score),
                score_type=SCORE_TYPE_POPULARITY,
                sources_label=str(row.recommendation_source),
            )

    if not selected_rows:
        return empty_postprocessed_df()

    return pd.DataFrame(selected_rows, columns=list(POSTPROCESSED_COLUMNS))
