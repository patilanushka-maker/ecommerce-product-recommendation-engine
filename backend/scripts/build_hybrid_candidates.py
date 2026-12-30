"""CLI script for Phase 10: generate, verify, and persist sample hybrid candidates.

Sample generation scope:
    Generates fused top-20 hybrid candidates for 6 representative users
    (4 warm users, 1 cold-start user, 1 unknown user) and saves them to
    ``artifacts/features/hybrid_candidates.parquet``.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_hybrid_candidates.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from recommender.candidates.cooccurrence import load_item_cooccurrence
from recommender.candidates.faiss_index import load_faiss_artifacts
from recommender.candidates.hybrid_candidate_generator import (
    generate_hybrid_candidates_with_diagnostics,
)
from recommender.candidates.popularity import load_product_popularity
from recommender.config.settings import get_settings
from recommender.utils.logging import configure_logging
from recommender.utils.paths import ensure_directory


def main() -> None:
    """Load Phase 6–9 artifacts, run hybrid candidate fusion, and verify outputs."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load training interactions, user features, and all 4 candidate artifacts
    train_interactions = pd.read_parquet(
        settings.data_processed_dir / "interaction_features.parquet"
    )
    user_features = pd.read_parquet(settings.data_processed_dir / "user_features.parquet")
    cooc_df = load_item_cooccurrence(settings.item_cooccurrence_path)
    content_sim_df = pd.read_parquet(settings.features_dir / "item_content_similarity.parquet")
    popularity_df = load_product_popularity(settings.features_dir / "product_popularity.parquet")
    faiss_bundle = load_faiss_artifacts(settings.indexes_dir)

    weights = settings.hybrid_source_weights
    warm_users = ["U0001", "U0002", "U0003", "U0004"]
    cold_user = (
        user_features.loc[user_features["total_interactions"] == 0, "user_id"]
        .sort_values()
        .iloc[0]
    )
    unknown_user = "U9999"
    sample_users = [
        ("warm", uid) for uid in warm_users
    ] + [("cold-start", cold_user), ("unknown", unknown_user)]

    print("\n=== Phase 10: Hybrid Candidate Generation & Fusion ===")
    print(f"Normalized source weights: {weights}")

    all_frames: list[pd.DataFrame] = []
    source_contribution_counter: Counter[str] = Counter()
    total_source_counts: Counter[str] = Counter()

    for role, uid in sample_users:
        seen = set(
            train_interactions.loc[
                train_interactions["user_id"].astype(str) == uid, "item_id"
            ].astype(str)
        )

        res1 = generate_hybrid_candidates_with_diagnostics(
            uid,
            train_interactions_df=train_interactions,
            cooccurrence_df=cooc_df,
            content_similarity_df=content_sim_df,
            faiss_bundle=faiss_bundle,
            popularity_df=popularity_df,
            weights=weights,
            max_candidates=20,
            per_source_limit=30,
        )
        res2 = generate_hybrid_candidates_with_diagnostics(
            uid,
            train_interactions_df=train_interactions,
            cooccurrence_df=cooc_df,
            content_similarity_df=content_sim_df,
            faiss_bundle=faiss_bundle,
            popularity_df=popularity_df,
            weights=weights,
            max_candidates=20,
            per_source_limit=30,
        )

        # Deterministic & integrity checks
        pd.testing.assert_frame_equal(res1.candidates, res2.candidates)
        assert res1.candidates["item_id"].is_unique, f"Duplicate items for {uid}!"
        overlap = seen.intersection(set(res1.candidates["item_id"].astype(str)))
        assert not overlap, f"Seen items leaked for {uid}: {overlap}"

        all_frames.append(res1.candidates)
        total_source_counts.update(res1.source_counts)
        for sources_str in res1.candidates["recommendation_sources"]:
            for src in str(sources_str).split(","):
                source_contribution_counter[src] += 1

        top3 = ", ".join(
            f"{r.item_id} ({r.hybrid_score:.3f} [{r.recommendation_sources}])"
            for r in res1.candidates.head(3).itertuples(index=False)
        )
        print(
            f"  [{role:<10s}] {uid}: seen={len(seen):2d} | per_source={res1.source_counts} | "
            f"fused={len(res1.candidates):2d} | deterministic=True | excluded_seen=True"
        )
        print(f"    top3: {top3}")

    combined_df = pd.concat(all_frames, ignore_index=True)

    # Save sample hybrid candidates artifact and verify reload round-trip
    out_path = ensure_directory(settings.features_dir) / "hybrid_candidates.parquet"
    combined_df.to_parquet(out_path, index=False)
    reloaded_df = pd.read_parquet(out_path)
    pd.testing.assert_frame_equal(combined_df, reloaded_df)

    print("\n=== Aggregate Sample Diagnostics (6 representative users) ===")
    print(f"Total raw per-source candidates: {dict(total_source_counts)}")
    print(f"Total fused rows saved:          {len(reloaded_df)} (unique items across sample: {reloaded_df['item_id'].nunique()})")
    print(f"Source contribution counts:      {dict(sorted(source_contribution_counter.items()))}")
    print(f"Artifact saved & reloaded:       {out_path} ({out_path.stat().st_size} bytes)")
    logger.info("Phase 10 hybrid candidate generation and verification completed cleanly.")


if __name__ == "__main__":
    main()
