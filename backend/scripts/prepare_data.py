"""CLI script for Phase 4: chronological splitting, implicit feedback, and Parquet export.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\prepare_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from recommender.config.settings import get_settings
from recommender.data.loader import load_all_datasets
from recommender.data.splitter import chronological_split, verify_no_data_leakage
from recommender.data.validator import validate_all
from recommender.features.implicit_feedback import (
    add_implicit_feedback_weights,
    aggregate_user_item_interactions,
)
from recommender.features.interaction_stats import compute_interaction_statistics
from recommender.utils.logging import configure_logging
from recommender.utils.paths import ensure_directory


def main() -> None:
    """Split raw events chronologically, compute training implicit feedback, and save Parquet files."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load and validate raw datasets (raw CSVs are never modified)
    datasets = load_all_datasets(settings.data_raw_dir)
    validate_all(datasets.users, datasets.items, datasets.events).raise_if_invalid()
    logger.info("Loaded and validated %d raw events.", len(datasets.events))

    # 2. Chronological split (70% train / 15% validation / 15% test)
    split = chronological_split(
        datasets.events,
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
    )
    verify_no_data_leakage(split.train, split.validation, split.test)

    # 3. Add implicit feedback weights (preserving original 'event' column)
    train_events = add_implicit_feedback_weights(split.train)
    val_events = add_implicit_feedback_weights(split.validation)
    test_events = add_implicit_feedback_weights(split.test)

    # 4. Aggregate user-product interaction strength strictly from TRAINING events only
    train_interactions = aggregate_user_item_interactions(train_events)

    # 5. Save processed Parquet files
    out_dir = ensure_directory(settings.data_processed_dir)
    outputs = {
        "train_events": out_dir / "train_events.parquet",
        "validation_events": out_dir / "validation_events.parquet",
        "test_events": out_dir / "test_events.parquet",
        "train_interactions": out_dir / "train_interactions.parquet",
    }
    train_events.to_parquet(outputs["train_events"], index=False)
    val_events.to_parquet(outputs["validation_events"], index=False)
    test_events.to_parquet(outputs["test_events"], index=False)
    train_interactions.to_parquet(outputs["train_interactions"], index=False)

    # 6. Reload saved Parquet files to verify persistence and compute training stats
    reloaded_train = pd.read_parquet(outputs["train_events"])
    reloaded_val = pd.read_parquet(outputs["validation_events"])
    reloaded_test = pd.read_parquet(outputs["test_events"])
    reloaded_interactions = pd.read_parquet(outputs["train_interactions"])
    verify_no_data_leakage(reloaded_train, reloaded_val, reloaded_test)

    train_stats = compute_interaction_statistics(reloaded_train, reloaded_interactions)

    print("\n=== Phase 4: Chronological Split & Implicit Feedback Summary ===")
    print(f"Train events:      {len(reloaded_train)} ({reloaded_train['ts'].min()} -> {reloaded_train['ts'].max()})")
    print(f"Validation events: {len(reloaded_val)} ({reloaded_val['ts'].min()} -> {reloaded_val['ts'].max()})")
    print(f"Test events:       {len(reloaded_test)} ({reloaded_test['ts'].min()} -> {reloaded_test['ts'].max()})")
    print(f"Train end cutoff:  {split.train_end_ts}")
    print(f"Val end cutoff:    {split.validation_end_ts}")
    print("\n=== Training Interaction Statistics (Train Split Only) ===")
    for key, value in train_stats.items():
        print(f"  {key}: {value}")
    logger.info("Saved 4 processed Parquet datasets to %s", out_dir)


if __name__ == "__main__":
    main()
