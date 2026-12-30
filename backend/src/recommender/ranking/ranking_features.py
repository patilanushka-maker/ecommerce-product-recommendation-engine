"""Leakage-safe ranking feature engineering for candidate user-item pairs.

Every historical statistic (user activity, product popularity, user-product
history, and user category preference) is computed strictly from
``history_events_df`` — never from future label-window events.
"""

from __future__ import annotations

import pandas as pd

from recommender.candidates.popularity import compute_product_popularity
from recommender.config.constants import EVENT_CART, EVENT_PURCHASE, EVENT_VIEW
from recommender.features.implicit_feedback import add_implicit_feedback_weights

IDENTIFIER_COLUMNS: tuple[str, ...] = ("user_id", "item_id")

RANKING_FEATURE_COLUMNS: tuple[str, ...] = (
    # User historical features (6)
    "user_total_interactions",
    "user_total_views",
    "user_total_carts",
    "user_total_purchases",
    "user_unique_products",
    "user_avg_interaction_strength",
    # Product historical features (7)
    "item_price",
    "item_total_interactions",
    "item_view_count",
    "item_cart_count",
    "item_purchase_count",
    "item_unique_users",
    "item_popularity_score",
    # User-product historical features (6)
    "up_prev_interaction_count",
    "up_prev_interaction_strength",
    "up_prev_views",
    "up_prev_carts",
    "up_prev_purchases",
    "up_previously_interacted",
    # Candidate-source features (6)
    "cooccurrence_rank_score",
    "content_rank_score",
    "faiss_rank_score",
    "popularity_rank_score",
    "hybrid_score",
    "num_contributing_sources",
    # User category preference features (3)
    "user_category_interaction_count",
    "user_category_purchase_count",
    "is_user_top_category",
)


def _count_sources(value: object) -> int:
    if value is None or pd.isna(value):
        return 0
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    return len(parts)


def build_ranking_features(
    candidates_df: pd.DataFrame,
    history_events_df: pd.DataFrame,
    items_df: pd.DataFrame,
    *,
    popularity_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build numerical LightGBM-ready ranking features for candidate rows.

    Args:
        candidates_df: Hybrid candidate DataFrame containing ``user_id``, ``item_id``,
            ``cooccurrence_rank_score``, ``content_rank_score``, ``faiss_rank_score``,
            ``popularity_rank_score``, ``hybrid_score``, and ``recommendation_sources``.
        history_events_df: Strictly historical events occurring BEFORE the label window.
        items_df: Product catalogue containing ``item_id``, ``category``, and ``price``.
        popularity_df: Optional precomputed historical popularity table (computed from
            ``history_events_df`` if omitted).

    Returns:
        DataFrame containing ``user_id``, ``item_id``, and all ``RANKING_FEATURE_COLUMNS``.
    """
    required_cands = {
        "user_id",
        "item_id",
        "cooccurrence_rank_score",
        "content_rank_score",
        "faiss_rank_score",
        "popularity_rank_score",
        "hybrid_score",
        "recommendation_sources",
    }
    missing_cands = sorted(required_cands - set(candidates_df.columns))
    if missing_cands:
        raise ValueError(f"candidates_df is missing required columns: {missing_cands}.")

    required_items = {"item_id", "category", "price"}
    missing_items = sorted(required_items - set(items_df.columns))
    if missing_items:
        raise ValueError(f"items_df is missing required columns: {missing_items}.")

    output_cols = list(IDENTIFIER_COLUMNS) + list(RANKING_FEATURE_COLUMNS)
    if candidates_df.empty:
        return pd.DataFrame(columns=output_cols)

    base = candidates_df[list(required_cands)].copy()
    base["user_id"] = base["user_id"].astype(str)
    base["item_id"] = base["item_id"].astype(str)
    base["num_contributing_sources"] = base["recommendation_sources"].map(_count_sources).astype(int)

    catalog = items_df[["item_id", "category", "price"]].copy()
    catalog["item_id"] = catalog["item_id"].astype(str)
    catalog["category"] = catalog["category"].astype(str)
    catalog["item_price"] = pd.to_numeric(catalog["price"], errors="raise").astype(float)

    # 1. Product historical popularity features (strictly from history_events_df)
    hist_pop = (
        popularity_df.copy()
        if popularity_df is not None
        else compute_product_popularity(items_df, history_events_df)
    )
    hist_pop["item_id"] = hist_pop["item_id"].astype(str)
    item_feats = catalog[["item_id", "category", "item_price"]].merge(
        hist_pop[
            [
                "item_id",
                "total_interactions",
                "view_count",
                "cart_count",
                "purchase_count",
                "unique_users",
                "popularity_score",
            ]
        ].rename(
            columns={
                "total_interactions": "item_total_interactions",
                "view_count": "item_view_count",
                "cart_count": "item_cart_count",
                "purchase_count": "item_purchase_count",
                "unique_users": "item_unique_users",
                "popularity_score": "item_popularity_score",
            }
        ),
        on="item_id",
        how="left",
    )

    df = base.merge(item_feats, on="item_id", how="left")

    # 2. Historical user, user-product, and user-category features
    if history_events_df is not None and not history_events_df.empty:
        weighted = (
            history_events_df.copy()
            if "event_weight" in history_events_df.columns
            else add_implicit_feedback_weights(history_events_df)
        )
        weighted["user_id"] = weighted["user_id"].astype(str)
        weighted["item_id"] = weighted["item_id"].astype(str)
        weighted["_v"] = (weighted["event"] == EVENT_VIEW).astype(int)
        weighted["_c"] = (weighted["event"] == EVENT_CART).astype(int)
        weighted["_p"] = (weighted["event"] == EVENT_PURCHASE).astype(int)

        # User aggregates
        user_agg = weighted.groupby("user_id", as_index=False).agg(
            user_total_interactions=("item_id", "count"),
            user_total_views=("_v", "sum"),
            user_total_carts=("_c", "sum"),
            user_total_purchases=("_p", "sum"),
            user_unique_products=("item_id", "nunique"),
            user_avg_interaction_strength=("event_weight", "mean"),
        )
        df = df.merge(user_agg, on="user_id", how="left")

        # User-product aggregates
        up_agg = weighted.groupby(["user_id", "item_id"], as_index=False).agg(
            up_prev_interaction_count=("event_weight", "count"),
            up_prev_interaction_strength=("event_weight", "sum"),
            up_prev_views=("_v", "sum"),
            up_prev_carts=("_c", "sum"),
            up_prev_purchases=("_p", "sum"),
        )
        up_agg["up_previously_interacted"] = 1
        df = df.merge(up_agg, on=["user_id", "item_id"], how="left")

        # User-category preference features (strictly from historical events)
        weighted_cat = weighted.merge(catalog[["item_id", "category"]], on="item_id", how="inner")
        user_cat_agg = weighted_cat.groupby(["user_id", "category"], as_index=False).agg(
            user_category_interaction_count=("item_id", "count"),
            user_category_purchase_count=("_p", "sum"),
        )
        # Identify each user's single most-interacted category deterministically
        top_cat = (
            user_cat_agg.sort_values(
                by=["user_id", "user_category_interaction_count", "category"],
                ascending=[True, False, True],
                kind="mergesort",
            )
            .drop_duplicates(subset=["user_id"], keep="first")[["user_id", "category"]]
            .rename(columns={"category": "_user_top_category"})
        )
        df = df.merge(user_cat_agg, on=["user_id", "category"], how="left")
        df = df.merge(top_cat, on="user_id", how="left")
        df["is_user_top_category"] = (
            df["category"].notna()
            & df["_user_top_category"].notna()
            & (df["category"] == df["_user_top_category"])
        ).astype(int)
        df = df.drop(columns=["_user_top_category"])
    else:
        for col in (
            "user_total_interactions",
            "user_total_views",
            "user_total_carts",
            "user_total_purchases",
            "user_unique_products",
            "up_prev_interaction_count",
            "up_prev_views",
            "up_prev_carts",
            "up_prev_purchases",
            "up_previously_interacted",
            "user_category_interaction_count",
            "user_category_purchase_count",
            "is_user_top_category",
        ):
            df[col] = 0
        df["user_avg_interaction_strength"] = 0.0
        df["up_prev_interaction_strength"] = 0.0

    # Fill cold-start / missing numerical values cleanly with 0 / 0.0
    int_feature_cols = (
        "user_total_interactions",
        "user_total_views",
        "user_total_carts",
        "user_total_purchases",
        "user_unique_products",
        "item_total_interactions",
        "item_view_count",
        "item_cart_count",
        "item_purchase_count",
        "item_unique_users",
        "up_prev_interaction_count",
        "up_prev_views",
        "up_prev_carts",
        "up_prev_purchases",
        "up_previously_interacted",
        "num_contributing_sources",
        "user_category_interaction_count",
        "user_category_purchase_count",
        "is_user_top_category",
    )
    for col in int_feature_cols:
        df[col] = df[col].fillna(0).astype(int)

    float_feature_cols = (
        "user_avg_interaction_strength",
        "item_price",
        "item_popularity_score",
        "up_prev_interaction_strength",
        "cooccurrence_rank_score",
        "content_rank_score",
        "faiss_rank_score",
        "popularity_rank_score",
        "hybrid_score",
    )
    for col in float_feature_cols:
        df[col] = df[col].fillna(0.0).astype(float).round(6)

    return df[output_cols].reset_index(drop=True)
