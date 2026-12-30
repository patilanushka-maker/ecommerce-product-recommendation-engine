"""CLI script for Phase 7: build, save, reload, and verify TF-IDF content similarity.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_content_similarity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from recommender.candidates.content_candidate_generator import generate_content_candidates
from recommender.candidates.content_similarity import (
    build_content_similarity,
    load_content_artifacts,
    save_content_artifacts,
)
from recommender.config.settings import get_settings
from recommender.data.loader import load_items
from recommender.utils.logging import configure_logging


def main() -> None:
    """Build TF-IDF content similarity on the full catalog and test sample candidates."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load entire product catalog (including cold-start items!)
    items_df = load_items(settings.raw_items_path)
    train_interactions = pd.read_parquet(
        settings.data_processed_dir / "interaction_features.parquet"
    )
    user_features = pd.read_parquet(settings.data_processed_dir / "user_features.parquet")

    logger.info(
        "Building TF-IDF content similarity for %d catalog products (max_neighbors=%d)...",
        len(items_df),
        settings.cooccurrence_max_neighbors,
    )
    artifacts = build_content_similarity(
        items_df,
        max_neighbors=settings.cooccurrence_max_neighbors,
    )

    # 2. Sanity checks
    sim_df = artifacts.similarity_df
    assert (sim_df["item_id"] != sim_df["related_item_id"]).all(), "Self-similarity found!"
    assert ((sim_df["similarity_score"] >= 0.0) & (sim_df["similarity_score"] <= 1.0)).all(), (
        "Similarity score out of [0, 1]!"
    )

    # 3. Save all 4 artifacts and reload to verify exact match
    saved_paths = save_content_artifacts(artifacts, settings.features_dir)
    reloaded = load_content_artifacts(settings.features_dir)

    assert reloaded.item_ids == artifacts.item_ids
    assert reloaded.tfidf_matrix.shape == artifacts.tfidf_matrix.shape
    assert np.allclose(
        (reloaded.tfidf_matrix - artifacts.tfidf_matrix).data, 0.0
    )
    pd.testing.assert_frame_equal(reloaded.similarity_df, artifacts.similarity_df)
    assert len(reloaded.vectorizer.vocabulary_) == len(artifacts.vectorizer.vocabulary_)

    # 4. Generate sample candidates for 4 active users + 1 cold-start user
    active_users = sorted(train_interactions["user_id"].unique().tolist())[:4]
    cold_users = (
        user_features.loc[user_features["total_interactions"] == 0, "user_id"]
        .sort_values()
        .tolist()[:1]
    )
    sample_users = active_users + cold_users

    print("\n=== Phase 7: TF-IDF Content Similarity Summary ===")
    print(f"Total products processed:      {len(items_df)}")
    print(f"TF-IDF matrix shape:           {reloaded.tfidf_matrix.shape}")
    print(f"Vocabulary terms:              {len(reloaded.vectorizer.vocabulary_)}")
    print(f"Products with neighbors:       {reloaded.similarity_df['item_id'].nunique()}")
    print(f"Total similarity relations:    {len(reloaded.similarity_df)}")
    print(f"Min similarity score:          {reloaded.similarity_df['similarity_score'].min():.6f}")
    print(f"Max similarity score:          {reloaded.similarity_df['similarity_score'].max():.6f}")
    print("Artifacts saved:")
    for name, path in saved_paths.items():
        print(f"  - {name}: {path.name} ({path.stat().st_size} bytes)")

    print(f"\n=== Sample Content Candidates ({len(sample_users)} users, top 10) ===")
    for uid in sample_users:
        seen = set(
            train_interactions.loc[train_interactions["user_id"] == uid, "item_id"].astype(str)
        )
        run1 = generate_content_candidates(
            uid, train_interactions, reloaded.similarity_df, max_candidates=10
        )
        run2 = generate_content_candidates(
            uid, train_interactions, reloaded.similarity_df, max_candidates=10
        )
        pd.testing.assert_frame_equal(run1, run2)
        overlap = seen.intersection(set(run1["item_id"].astype(str)))
        assert not overlap, f"Seen items leaked for {uid}: {overlap}"

        top_preview = (
            ", ".join(f"{r.item_id} ({r.candidate_score:.3f})" for r in run1.head(3).itertuples())
            if not run1.empty
            else "none (cold-start)"
        )
        print(
            f"  {uid}: seen={len(seen):2d} | candidates={len(run1):2d} | "
            f"deterministic=True | excluded_seen=True | top3=[{top_preview}]"
        )

    logger.info("Phase 7 TF-IDF build, reload verification, and sample checks completed cleanly.")


if __name__ == "__main__":
    main()
