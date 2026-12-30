"""CLI script for Phase 9: build, validate, save, and test popularity fallback.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_popularity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from recommender.candidates.popularity import (
    compute_product_popularity,
    load_product_popularity,
    save_product_popularity,
)
from recommender.candidates.popularity_candidate_generator import (
    generate_popularity_candidates,
)
from recommender.config.settings import get_settings
from recommender.data.loader import load_items
from recommender.utils.logging import configure_logging


def main() -> None:
    """Build product popularity from training events only and verify fallback candidates."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load catalogue and TRAINING events/interactions only
    items_df = load_items(settings.raw_items_path)
    train_events_path = settings.data_processed_dir / "train_events.parquet"
    train_interactions_path = settings.data_processed_dir / "interaction_features.parquet"
    user_features_path = settings.data_processed_dir / "user_features.parquet"

    for path in (train_events_path, train_interactions_path, user_features_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required processed file missing: '{path}'. Run Phases 4–5 scripts first."
            )

    train_events_df = pd.read_parquet(train_events_path)
    train_interactions_df = pd.read_parquet(train_interactions_path)
    user_features_df = pd.read_parquet(user_features_path)

    logger.info(
        "Computing global and category popularity for %d products from %d training events...",
        len(items_df),
        len(train_events_df),
    )

    # 2. Compute popularity, save, reload, and validate round-trip
    pop_df = compute_product_popularity(items_df, train_events_df)
    output_path = settings.features_dir / "product_popularity.parquet"
    save_product_popularity(pop_df, output_path)
    reloaded = load_product_popularity(output_path)

    pd.testing.assert_frame_equal(pop_df, reloaded)
    assert len(reloaded) == len(items_df), "Not all catalogue products represented!"
    assert reloaded["item_id"].is_unique, "Duplicate item_id in popularity table!"

    zero_pop_count = int((reloaded["popularity_score"] == 0.0).sum())

    print("\n=== Phase 9: Popularity Fallback Summary ===")
    print(f"Artifact saved to:            {output_path} ({output_path.stat().st_size} bytes)")
    print(f"Catalogue products processed: {len(reloaded)}")
    print(f"Zero-interaction products:    {zero_pop_count}")

    print("\n--- Top 5 Global Popularity ---")
    for row in reloaded.head(5).itertuples(index=False):
        print(
            f"  #{row.global_rank}: {row.item_id} ({row.category}) | "
            f"score={row.popularity_score:.1f} | events={row.total_interactions} "
            f"(v={row.view_count}, c={row.cart_count}, p={row.purchase_count}) | "
            f"users={row.unique_users}"
        )

    print("\n--- #1 Product Per Category ---")
    top_per_cat = reloaded.loc[reloaded["category_rank"] == 1].sort_values("category")
    for row in top_per_cat.itertuples(index=False):
        print(
            f"  {row.category:<18s} -> {row.item_id} | score={row.popularity_score:.1f} "
            f"| global_rank=#{row.global_rank}"
        )

    # 3. Verify warm, cold-start, and unknown users
    warm_user = "U0001"
    cold_users = (
        user_features_df.loc[user_features_df["total_interactions"] == 0, "user_id"]
        .sort_values()
        .tolist()
    )
    cold_user = cold_users[0]
    unknown_user = "U9999"

    print("\n=== Sample Fallback Candidates (Top 10) ===")
    for label, uid in (
        ("Warm user", warm_user),
        ("Cold-start user", cold_user),
        ("Unknown user", unknown_user),
    ):
        seen = set(
            train_interactions_df.loc[
                train_interactions_df["user_id"].astype(str) == uid, "item_id"
            ].astype(str)
        )
        run1 = generate_popularity_candidates(
            uid, reloaded, train_interactions_df, max_candidates=10
        )
        run2 = generate_popularity_candidates(
            uid, reloaded, train_interactions_df, max_candidates=10
        )
        pd.testing.assert_frame_equal(run1, run2)
        assert run1["item_id"].is_unique
        overlap = seen.intersection(set(run1["item_id"].astype(str)))
        assert not overlap, f"Seen items leaked for {uid}: {overlap}"

        sources = run1["recommendation_source"].value_counts().to_dict()
        top3 = ", ".join(
            f"{r.item_id} ({r.candidate_score:.0f}, {r.recommendation_source})"
            for r in run1.head(3).itertuples(index=False)
        )
        print(
            f"  {label:<15s} ({uid}): seen={len(seen):2d} | returned={len(run1):2d} | "
            f"excluded_seen=True | deterministic=True | sources={sources}"
        )
        print(f"    top3: {top3}")

    logger.info("Phase 9 popularity build and fallback verification completed cleanly.")


if __name__ == "__main__":
    main()
