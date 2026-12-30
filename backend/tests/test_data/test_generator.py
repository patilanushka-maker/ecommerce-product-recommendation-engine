"""Unit tests for synthetic dataset generation and reproducibility."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from recommender.config.constants import (
    EVENTS_REQUIRED_COLUMNS,
    ITEMS_REQUIRED_COLUMNS,
    SUPPORTED_EVENT_TYPES,
    USERS_REQUIRED_COLUMNS,
)
from recommender.data.generator import (
    SyntheticDataConfig,
    generate_synthetic_datasets,
    save_datasets,
)


def test_generate_synthetic_datasets_schema_and_values() -> None:
    """Generated DataFrames should have expected columns, unique IDs, and valid values."""
    cfg = SyntheticDataConfig(num_users=25, num_items=20, num_events=150, random_seed=42)
    ds = generate_synthetic_datasets(cfg)

    assert tuple(ds.users.columns) == USERS_REQUIRED_COLUMNS
    assert tuple(ds.items.columns) == ITEMS_REQUIRED_COLUMNS
    assert tuple(ds.events.columns) == EVENTS_REQUIRED_COLUMNS

    assert len(ds.users) == 25
    assert len(ds.items) == 20
    assert len(ds.events) == 150

    assert ds.users["user_id"].is_unique
    assert ds.items["item_id"].is_unique
    assert (ds.items["price"] > 0).all()
    assert set(ds.events["event"].unique()).issubset(set(SUPPORTED_EVENT_TYPES))
    assert set(ds.events["user_id"]).issubset(set(ds.users["user_id"]))
    assert set(ds.events["item_id"]).issubset(set(ds.items["item_id"]))


def test_generator_is_reproducible_with_same_seed() -> None:
    """Running generation twice with the same seed must produce identical DataFrames."""
    cfg = SyntheticDataConfig(num_users=20, num_items=15, num_events=100, random_seed=123)
    run_a = generate_synthetic_datasets(cfg)
    run_b = generate_synthetic_datasets(cfg)

    pd.testing.assert_frame_equal(run_a.users, run_b.users)
    pd.testing.assert_frame_equal(run_a.items, run_b.items)
    pd.testing.assert_frame_equal(run_a.events, run_b.events)


def test_generator_differs_with_different_seed() -> None:
    """Different seeds should produce different synthetic event histories."""
    run_a = generate_synthetic_datasets(
        SyntheticDataConfig(num_users=20, num_items=15, num_events=100, random_seed=1)
    )
    run_b = generate_synthetic_datasets(
        SyntheticDataConfig(num_users=20, num_items=15, num_events=100, random_seed=2)
    )
    assert not run_a.events.equals(run_b.events)


def test_save_datasets_writes_three_csvs(tmp_path: Path) -> None:
    """save_datasets should persist users.csv, items.csv, and events.csv."""
    ds = generate_synthetic_datasets(
        SyntheticDataConfig(num_users=10, num_items=10, num_events=40, random_seed=42)
    )
    paths = save_datasets(ds, tmp_path)

    for key in ("users", "items", "events"):
        assert paths[key].is_file()
        assert paths[key].stat().st_size > 0


def test_invalid_generator_config_raises() -> None:
    """Invalid synthetic config sizes must raise ValueError."""
    with pytest.raises(ValueError):
        SyntheticDataConfig(num_users=1)
    with pytest.raises(ValueError):
        SyntheticDataConfig(num_items=2)
    with pytest.raises(ValueError):
        SyntheticDataConfig(num_events=0)
