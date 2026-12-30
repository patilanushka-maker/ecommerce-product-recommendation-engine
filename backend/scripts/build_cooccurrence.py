"""CLI script for Phase 6: build, validate, save, and test item-item co-occurrence.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_cooccurrence.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from recommender.candidates.candidate_generator import generate_cooccurrence_candidates
from recommender.candidates.cooccurrence import (
    build_item_cooccurrence,
    load_item_cooccurrence,
    save_item_cooccurrence,
)
from recommender.config.settings import get_settings
from recommender.utils.logging import configure_logging


def main() -> None:
    """Build item-item co-occurrence from training interactions and test candidate generation."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    interactions_path = settings.data_processed_dir / "interaction_features.parquet"
    if not interactions_path.exists():
        raise FileNotFoundError(
            f"Training interaction features not found at '{interactions_path}'. "
            "Run backend/scripts/build_features.py first."
        )

    train_interactions = pd.read_parquet(interactions_path)
    user_features = pd.read_parquet(settings.data_processed_dir / "user_features.parquet")

    logger.info(
        "Building item-item co-occurrence from %d training interaction pairs (max_neighbors=%d)...",
        len(train_interactions),
        settings.cooccurrence_max_neighbors,
    )
    cooc_df = build_item_cooccurrence(
        train_interactions,
        max_neighbors=settings.cooccurrence_max_neighbors,
    )

    # Sanity checks on similarity bounds and no self-similarity
    assert (cooc_df["item_id"] != cooc_df["related_item_id"]).all(), "Self-similarity found!"
    assert ((cooc_df["similarity_score"] >= 0.0) & (cooc_df["similarity_score"] <= 1.0)).all(), (
        "Similarity score out of [0, 1]!"
    )

    saved_path = save_item_cooccurrence(cooc_df, settings.item_cooccurrence_path)
    reloaded = load_item_cooccurrence(saved_path)
    pd.testing.assert_frame_equal(cooc_df, reloaded)

    # Pick 4 active sample users + 1 cold-start user to validate candidate generation
    active_users = sorted(train_interactions["user_id"].unique().tolist())[:4]
    cold_users = (
        user_features.loc[user_features["total_interactions"] == 0, "user_id"]
        .sort_values()
        .tolist()[:1]
    )
    sample_users = active_users + cold_users

    print("\n=== Phase 6: Item-Item Co-occurrence Summary ===")
    print(f"Artifact saved to:         {saved_path}")
    print(f"Total relationships:       {len(reloaded)}")
    print(f"Products with neighbors:   {reloaded['item_id'].nunique()}")
    print(f"Min similarity score:      {reloaded['similarity_score'].min():.6f}")
    print(f"Max similarity score:      {reloaded['similarity_score'].max():.6f}")
    print(f"Max neighbors per item:    {int(reloaded.groupby('item_id').size().max())}")

    print(f"\n=== Sample Candidate Generation ({len(sample_users)} users, top 10) ===")
    for uid in sample_users:
        seen = set(
            train_interactions.loc[train_interactions["user_id"] == uid, "item_id"].astype(str)
        )
        run1 = generate_cooccurrence_candidates(
            uid, train_interactions, reloaded, max_candidates=10
        )
        run2 = generate_cooccurrence_candidates(
            uid, train_interactions, reloaded, max_candidates=10
        )
        pd.testing.assert_frame_equal(run1, run2)
        overlap = seen.intersection(set(run1["item_id"].astype(str)))
        assert not overlap, f"Seen items leaked into candidates for {uid}: {overlap}"

        top_preview = (
            ", ".join(f"{r.item_id} ({r.candidate_score:.3f})" for r in run1.head(3).itertuples())
            if not run1.empty
            else "none (cold-start)"
        )
        print(
            f"  {uid}: seen={len(seen):2d} | candidates={len(run1):2d} | "
            f"deterministic=True | excluded_seen=True | top3=[{top_preview}]"
        )

    logger.info("Phase 6 co-occurrence build and candidate checks completed cleanly.")


if __name__ == "__main__":
    main()
