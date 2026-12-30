"""CLI script for Phase 5: build, validate, save, and summarize training-only feature tables.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from recommender.config.settings import get_settings
from recommender.data.loader import load_items, load_users
from recommender.features.feature_validator import validate_all_features
from recommender.features.implicit_feedback import add_implicit_feedback_weights
from recommender.features.interaction_features import build_interaction_features
from recommender.features.item_features import build_item_features
from recommender.features.user_features import build_user_features
from recommender.utils.logging import configure_logging
from recommender.utils.paths import ensure_directory


def main() -> None:
    """Build user, product, and interaction feature tables strictly from training data."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load original catalogs (never modified)
    users_df = load_users(settings.raw_users_path)
    items_df = load_items(settings.raw_items_path)

    # 2. Load TRAINING split events only (prevents validation/test leakage)
    train_events_path = settings.data_processed_dir / "train_events.parquet"
    if not train_events_path.exists():
        raise FileNotFoundError(
            f"Training split not found at '{train_events_path}'. "
            "Run backend/scripts/prepare_data.py first."
        )
    train_events_df = pd.read_parquet(train_events_path)

    # 3. Ensure implicit feedback weights exist
    if "event_weight" not in train_events_df.columns:
        train_events_df = add_implicit_feedback_weights(train_events_df)

    logger.info(
        "Building features from %d users, %d items, and %d training events...",
        len(users_df),
        len(items_df),
        len(train_events_df),
    )

    # 4. Generate all three feature tables
    user_features_df = build_user_features(users_df, train_events_df)
    item_features_df = build_item_features(items_df, train_events_df)
    interaction_features_df = build_interaction_features(train_events_df)

    # 5. Validate generated feature tables
    validation = validate_all_features(
        user_features_df,
        item_features_df,
        interaction_features_df,
        users_df=users_df,
        items_df=items_df,
    )
    validation.raise_if_invalid()
    logger.info("All three feature tables validated cleanly.")

    # 6. Save to data/processed/ as Parquet
    out_dir = ensure_directory(settings.data_processed_dir)
    paths = {
        "user_features": out_dir / "user_features.parquet",
        "item_features": out_dir / "item_features.parquet",
        "interaction_features": out_dir / "interaction_features.parquet",
    }
    user_features_df.to_parquet(paths["user_features"], index=False)
    item_features_df.to_parquet(paths["item_features"], index=False)
    interaction_features_df.to_parquet(paths["interaction_features"], index=False)

    # 7. Reload and re-verify saved Parquet files
    reloaded_users = pd.read_parquet(paths["user_features"])
    reloaded_items = pd.read_parquet(paths["item_features"])
    reloaded_interactions = pd.read_parquet(paths["interaction_features"])
    validate_all_features(
        reloaded_users,
        reloaded_items,
        reloaded_interactions,
        users_df=users_df,
        items_df=items_df,
    ).raise_if_invalid()

    cold_start_users = int((reloaded_users["total_interactions"] == 0).sum())
    cold_start_items = int((reloaded_items["total_interactions"] == 0).sum())

    print("\n=== Phase 5: Feature Engineering Summary ===")
    print(f"User feature records:        {len(reloaded_users)} (cold-start users: {cold_start_users})")
    print(f"Product feature records:     {len(reloaded_items)} (cold-start products: {cold_start_items})")
    print(f"Interaction feature records: {len(reloaded_interactions)}")
    print(f"Reference train max ts:      {train_events_df['ts'].max()}")
    print("\n--- User Feature Highlights ---")
    print(f"  Avg account_age_days:              {reloaded_users['account_age_days'].mean():.2f}")
    print(f"  Avg total_interactions (all):      {reloaded_users['total_interactions'].mean():.2f}")
    print(f"  Avg unique_products_interacted:    {reloaded_users['unique_products_interacted'].mean():.2f}")
    print(f"  Avg user interaction strength:     {reloaded_users['average_interaction_strength'].mean():.4f}")
    print("\n--- Product Feature Highlights ---")
    print(f"  Avg price:                         {reloaded_items['price'].mean():.2f}")
    print(f"  Avg total_interactions (all):      {reloaded_items['total_interactions'].mean():.2f}")
    print(f"  Avg unique_users (all):            {reloaded_items['unique_users'].mean():.2f}")
    print(f"  Avg item interaction strength:     {reloaded_items['average_interaction_strength'].mean():.4f}")
    print("\n--- Interaction Feature Highlights ---")
    print(f"  Avg pair interaction_count:        {reloaded_interactions['interaction_count'].mean():.4f}")
    print(f"  Avg pair interaction_strength:     {reloaded_interactions['interaction_strength'].mean():.4f}")
    logger.info("Saved and verified 3 feature Parquet tables in %s", out_dir)


if __name__ == "__main__":
    main()
