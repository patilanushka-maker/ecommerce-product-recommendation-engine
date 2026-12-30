"""CLI script for Phase 11: build leakage-safe training and validation ranking datasets.

Temporal design (test_events.parquet is NEVER touched):
    A. Training ranking dataset (`ranking_train.parquet`):
       - Feature history: earlier 75% of `train_events.parquet`
       - Label window:    later 25% of `train_events.parquet`
    B. Validation ranking dataset (`ranking_validation.parquet`):
       - Feature history: full `train_events.parquet`
       - Label window:    full `validation_events.parquet`

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_ranking_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from recommender.candidates.faiss_index import load_faiss_artifacts
from recommender.config.settings import get_settings
from recommender.data.loader import load_items
from recommender.ranking.dataset_builder import (
    build_ranking_dataset,
    split_events_two_way_chronological,
)
from recommender.ranking.feature_validator import LABEL_COLUMN, validate_ranking_dataset
from recommender.ranking.ranking_features import RANKING_FEATURE_COLUMNS
from recommender.utils.logging import configure_logging
from recommender.utils.paths import ensure_directory


def _label_distribution(df: pd.DataFrame) -> dict[str, int]:
    counts = df[LABEL_COLUMN].value_counts().sort_index()
    return {str(int(k)): int(v) for k, v in counts.items()}


def main() -> None:
    """Build, validate, persist, and reload ranking train & validation datasets."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load catalogue, train & validation splits (NEVER load test_events.parquet)
    items_df = load_items(settings.raw_items_path)
    train_events = pd.read_parquet(settings.data_processed_dir / "train_events.parquet")
    val_events = pd.read_parquet(settings.data_processed_dir / "validation_events.parquet")
    content_sim_df = pd.read_parquet(settings.features_dir / "item_content_similarity.parquet")
    faiss_bundle = load_faiss_artifacts(settings.indexes_dir)

    # 2. Internal chronological split inside train_events (75% history / 25% labels)
    train_hist_events, train_label_events, inner_cutoff = split_events_two_way_chronological(
        train_events, history_ratio=0.75
    )

    logger.info(
        "Building ranking_train (history=%d events, labels=%d events)...",
        len(train_hist_events),
        len(train_label_events),
    )
    ranking_train = build_ranking_dataset(
        train_hist_events,
        train_label_events,
        items_df,
        content_similarity_df=content_sim_df,
        faiss_bundle=faiss_bundle,
        weights=settings.hybrid_source_weights,
        max_candidates_per_user=20,
        per_source_limit=30,
        cooccurrence_max_neighbors=settings.cooccurrence_max_neighbors,
        dataset_name="ranking_train",
    )

    logger.info(
        "Building ranking_validation (history=%d events, labels=%d events)...",
        len(train_events),
        len(val_events),
    )
    ranking_val = build_ranking_dataset(
        train_events,
        val_events,
        items_df,
        content_similarity_df=content_sim_df,
        faiss_bundle=faiss_bundle,
        weights=settings.hybrid_source_weights,
        max_candidates_per_user=20,
        per_source_limit=30,
        cooccurrence_max_neighbors=settings.cooccurrence_max_neighbors,
        dataset_name="ranking_validation",
    )

    # 3. Cross-validate schema consistency between train and validation
    validate_ranking_dataset(
        ranking_train,
        feature_columns=RANKING_FEATURE_COLUMNS,
        dataset_name="ranking_train",
    ).raise_if_invalid()
    validate_ranking_dataset(
        ranking_val,
        feature_columns=RANKING_FEATURE_COLUMNS,
        reference_feature_columns=RANKING_FEATURE_COLUMNS,
        dataset_name="ranking_validation",
    ).raise_if_invalid()

    # 4. Save Parquet datasets and feature manifest
    out_dir = ensure_directory(settings.features_dir)
    train_out = out_dir / "ranking_train.parquet"
    val_out = out_dir / "ranking_validation.parquet"
    manifest_out = out_dir / "ranking_feature_manifest.json"

    ranking_train.to_parquet(train_out, index=False)
    ranking_val.to_parquet(val_out, index=False)

    manifest = {
        "feature_count": len(RANKING_FEATURE_COLUMNS),
        "feature_names": list(RANKING_FEATURE_COLUMNS),
        "feature_dtypes": {
            col: str(ranking_train[col].dtype) for col in RANKING_FEATURE_COLUMNS
        },
        "label_column": LABEL_COLUMN,
        "random_seed": settings.random_seed,
        "training_dataset": {
            "rows": int(len(ranking_train)),
            "unique_users": int(ranking_train["user_id"].nunique()),
            "unique_items": int(ranking_train["item_id"].nunique()),
            "history_events": int(len(train_hist_events)),
            "label_events": int(len(train_label_events)),
            "feature_history_window": {
                "start": str(train_hist_events["ts"].min()),
                "end": str(train_hist_events["ts"].max()),
            },
            "label_window": {
                "start": str(train_label_events["ts"].min()),
                "end": str(train_label_events["ts"].max()),
            },
            "inner_cutoff_ts": inner_cutoff,
            "label_distribution": _label_distribution(ranking_train),
        },
        "validation_dataset": {
            "rows": int(len(ranking_val)),
            "unique_users": int(ranking_val["user_id"].nunique()),
            "unique_items": int(ranking_val["item_id"].nunique()),
            "history_events": int(len(train_events)),
            "label_events": int(len(val_events)),
            "feature_history_window": {
                "start": str(train_events["ts"].min()),
                "end": str(train_events["ts"].max()),
            },
            "label_window": {
                "start": str(val_events["ts"].min()),
                "end": str(val_events["ts"].max()),
            },
            "label_distribution": _label_distribution(ranking_val),
        },
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 5. Reload and verify exact round-trip equality
    reloaded_train = pd.read_parquet(train_out)
    reloaded_val = pd.read_parquet(val_out)
    pd.testing.assert_frame_equal(ranking_train, reloaded_train)
    pd.testing.assert_frame_equal(ranking_val, reloaded_val)

    train_nans = int(reloaded_train[list(RANKING_FEATURE_COLUMNS)].isna().sum().sum())
    val_nans = int(reloaded_val[list(RANKING_FEATURE_COLUMNS)].isna().sum().sum())
    train_infs = int(np.isinf(reloaded_train[list(RANKING_FEATURE_COLUMNS)].to_numpy(dtype=float)).sum())
    val_infs = int(np.isinf(reloaded_val[list(RANKING_FEATURE_COLUMNS)].to_numpy(dtype=float)).sum())
    train_dups = int(reloaded_train.duplicated(subset=["user_id", "item_id"]).sum())
    val_dups = int(reloaded_val.duplicated(subset=["user_id", "item_id"]).sum())

    print("\n=== Phase 11: Ranking Dataset Preparation Summary ===")
    print(f"Features ({len(RANKING_FEATURE_COLUMNS)}): {', '.join(RANKING_FEATURE_COLUMNS)}")
    print(f"\n[ranking_train.parquet] ({train_out.stat().st_size} bytes)")
    print(f"  History window: {manifest['training_dataset']['feature_history_window']}")
    print(f"  Label window:   {manifest['training_dataset']['label_window']}")
    print(
        f"  Rows: {len(reloaded_train)} | Users: {reloaded_train['user_id'].nunique()} | "
        f"Items: {reloaded_train['item_id'].nunique()}"
    )
    print(f"  Label dist:     {manifest['training_dataset']['label_distribution']}")
    print(f"  NaNs={train_nans} | Infs={train_infs} | DupPairs={train_dups}")

    print(f"\n[ranking_validation.parquet] ({val_out.stat().st_size} bytes)")
    print(f"  History window: {manifest['validation_dataset']['feature_history_window']}")
    print(f"  Label window:   {manifest['validation_dataset']['label_window']}")
    print(
        f"  Rows: {len(reloaded_val)} | Users: {reloaded_val['user_id'].nunique()} | "
        f"Items: {reloaded_val['item_id'].nunique()}"
    )
    print(f"  Label dist:     {manifest['validation_dataset']['label_distribution']}")
    print(f"  NaNs={val_nans} | Infs={val_infs} | DupPairs={val_dups}")
    print(f"\nManifest saved:   {manifest_out} ({manifest_out.stat().st_size} bytes)")
    print("Reload round-trip: EXACT MATCH")
    logger.info("Phase 11 ranking dataset build and validation completed cleanly.")


if __name__ == "__main__":
    main()
