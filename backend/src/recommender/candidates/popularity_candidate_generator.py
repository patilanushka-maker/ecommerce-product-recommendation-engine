"""Popularity-based fallback candidate generator for warm, cold-start, and unknown users.

Behaviour:
    - Warm users (with training history):
        1. Rank the user's preferred categories by total training interaction strength.
        2. Retrieve unseen popular products from those categories first
           (recommendation_source = "category_popularity").
        3. If fewer than ``max_candidates`` are available, fill remaining slots
           using unseen globally popular products
           (recommendation_source = "global_popularity").
    - Cold-start users (0 training interactions) & Unknown users:
        Return top globally popular products without assuming any category
        preference (recommendation_source = "global_popularity").
"""

from __future__ import annotations

import pandas as pd

POPULARITY_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "item_id",
    "candidate_score",
    "recommendation_source",
)

SOURCE_CATEGORY_POPULARITY = "category_popularity"
SOURCE_GLOBAL_POPULARITY = "global_popularity"


def _empty_popularity_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "candidate_score": pd.Series(dtype="float64"),
            "recommendation_source": pd.Series(dtype="string"),
        }
    )


def generate_popularity_candidates(
    user_id: str,
    popularity_df: pd.DataFrame,
    train_interactions_df: pd.DataFrame | None = None,
    *,
    max_candidates: int = 10,
) -> pd.DataFrame:
    """Generate deterministic popularity-based fallback candidates for ``user_id``.

    Args:
        user_id: Target user identifier (may be warm, cold-start, or unknown).
        popularity_df: Product popularity table built from training data only.
        train_interactions_df: Optional training interaction table containing
            ``user_id``, ``item_id``, and ``interaction_strength`` (or ``event_weight``).
        max_candidates: Maximum number of candidates to return (must be >= 1).

    Returns:
        DataFrame with columns:
        ``user_id``, ``item_id``, ``candidate_score``, ``recommendation_source``.
    """
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    if not str(user_id).strip():
        raise ValueError("user_id must not be empty.")

    required_pop = {"item_id", "category", "popularity_score", "global_rank", "category_rank"}
    missing_pop = sorted(required_pop - set(popularity_df.columns))
    if missing_pop:
        raise ValueError(f"popularity_df is missing required columns: {missing_pop}.")

    if popularity_df.empty:
        return _empty_popularity_candidates_df()

    uid = str(user_id)
    pop = popularity_df.copy()
    pop["item_id"] = pop["item_id"].astype(str)
    pop["category"] = pop["category"].astype(str)

    # Sort globally once for deterministic global fallback
    global_sorted = pop.sort_values(
        by=["global_rank", "item_id"], ascending=[True, True], kind="mergesort"
    )

    # Check if user has training interaction history
    user_history = pd.DataFrame()
    if train_interactions_df is not None and not train_interactions_df.empty:
        if {"user_id", "item_id"}.issubset(train_interactions_df.columns):
            user_history = train_interactions_df.loc[
                train_interactions_df["user_id"].astype(str) == uid
            ].copy()

    selected_rows: list[dict[str, object]] = []
    selected_items: set[str] = set()

    if not user_history.empty:
        # Warm user: exclude already-interacted products and prefer stronger categories
        user_history["item_id"] = user_history["item_id"].astype(str)
        seen_items = set(user_history["item_id"])

        weight_col = (
            "interaction_strength"
            if "interaction_strength" in user_history.columns
            else ("event_weight" if "event_weight" in user_history.columns else None)
        )
        if weight_col is not None:
            user_history["_strength"] = user_history[weight_col].astype(float)
        else:
            user_history["_strength"] = 1.0

        # Map user's historical items to their categories and rank preferred categories
        item_to_cat = pop[["item_id", "category"]]
        user_cats = user_history.merge(item_to_cat, on="item_id", how="inner")
        if not user_cats.empty:
            cat_strengths = (
                user_cats.groupby("category", as_index=False)["_strength"]
                .sum()
                .sort_values(
                    by=["_strength", "category"],
                    ascending=[False, True],
                    kind="mergesort",
                )
            )
            preferred_categories = cat_strengths["category"].tolist()

            for category in preferred_categories:
                if len(selected_rows) >= max_candidates:
                    break
                cat_candidates = pop.loc[pop["category"] == category].sort_values(
                    by=["category_rank", "item_id"],
                    ascending=[True, True],
                    kind="mergesort",
                )
                for row in cat_candidates.itertuples(index=False):
                    if len(selected_rows) >= max_candidates:
                        break
                    if row.item_id in seen_items or row.item_id in selected_items:
                        continue
                    selected_items.add(row.item_id)
                    selected_rows.append(
                        {
                            "user_id": uid,
                            "item_id": row.item_id,
                            "candidate_score": float(row.popularity_score),
                            "recommendation_source": SOURCE_CATEGORY_POPULARITY,
                        }
                    )

        # Fill any remaining slots with unseen globally popular products
        if len(selected_rows) < max_candidates:
            for row in global_sorted.itertuples(index=False):
                if len(selected_rows) >= max_candidates:
                    break
                if row.item_id in seen_items or row.item_id in selected_items:
                    continue
                selected_items.add(row.item_id)
                selected_rows.append(
                    {
                        "user_id": uid,
                        "item_id": row.item_id,
                        "candidate_score": float(row.popularity_score),
                        "recommendation_source": SOURCE_GLOBAL_POPULARITY,
                    }
                )
    else:
        # Cold-start or unknown user: use global popularity directly
        for row in global_sorted.head(max_candidates).itertuples(index=False):
            selected_rows.append(
                {
                    "user_id": uid,
                    "item_id": row.item_id,
                    "candidate_score": float(row.popularity_score),
                    "recommendation_source": SOURCE_GLOBAL_POPULARITY,
                }
            )

    if not selected_rows:
        return _empty_popularity_candidates_df()

    return pd.DataFrame(selected_rows, columns=list(POPULARITY_CANDIDATE_COLUMNS))
