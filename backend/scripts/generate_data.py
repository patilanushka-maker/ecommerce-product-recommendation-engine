"""CLI script to generate, validate, and summarize synthetic e-commerce datasets.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\generate_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as a script from the repository root
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender.config.settings import get_settings
from recommender.data.generator import (
    SyntheticDataConfig,
    generate_synthetic_datasets,
    save_datasets,
)
from recommender.data.loader import load_all_datasets
from recommender.data.summary import format_summary, summarize_datasets
from recommender.data.validator import validate_all
from recommender.utils.logging import configure_logging


def main() -> None:
    """Generate raw and sample datasets, validate them, and print summaries."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Full synthetic dataset -> data/raw/
    raw_config = SyntheticDataConfig(
        num_users=500,
        num_items=200,
        num_events=8000,
        random_seed=settings.random_seed,
    )
    logger.info(
        "Generating raw synthetic dataset (users=%d, items=%d, events=%d, seed=%d)...",
        raw_config.num_users,
        raw_config.num_items,
        raw_config.num_events,
        raw_config.random_seed,
    )
    raw_datasets = generate_synthetic_datasets(raw_config)
    save_datasets(raw_datasets, settings.data_raw_dir)

    # Reload from disk and validate
    loaded_raw = load_all_datasets(settings.data_raw_dir)
    raw_validation = validate_all(loaded_raw.users, loaded_raw.items, loaded_raw.events)
    raw_validation.raise_if_invalid()
    logger.info("Raw dataset validated successfully at %s", settings.data_raw_dir)
    print("\n[RAW DATASET]")
    print(format_summary(summarize_datasets(loaded_raw.users, loaded_raw.items, loaded_raw.events)))

    # 2. Small inspectable sample dataset -> data/sample/
    sample_config = SyntheticDataConfig(
        num_users=30,
        num_items=25,
        num_events=250,
        random_seed=settings.random_seed,
    )
    logger.info(
        "Generating sample synthetic dataset (users=%d, items=%d, events=%d, seed=%d)...",
        sample_config.num_users,
        sample_config.num_items,
        sample_config.num_events,
        sample_config.random_seed,
    )
    sample_datasets = generate_synthetic_datasets(sample_config)
    save_datasets(sample_datasets, settings.data_sample_dir)

    loaded_sample = load_all_datasets(settings.data_sample_dir)
    sample_validation = validate_all(
        loaded_sample.users, loaded_sample.items, loaded_sample.events
    )
    sample_validation.raise_if_invalid()
    logger.info("Sample dataset validated successfully at %s", settings.data_sample_dir)
    print("\n[SAMPLE DATASET]")
    print(
        format_summary(
            summarize_datasets(loaded_sample.users, loaded_sample.items, loaded_sample.events)
        )
    )


if __name__ == "__main__":
    main()
