"""Unit tests for CSV dataset loading and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from recommender.data.generator import (
    SyntheticDataConfig,
    generate_synthetic_datasets,
    save_datasets,
)
from recommender.data.loader import load_all_datasets, load_events, load_items, load_users


def test_load_all_datasets_success(tmp_path: Path) -> None:
    """Valid generated CSVs should load cleanly into DataFrames."""
    ds = generate_synthetic_datasets(
        SyntheticDataConfig(num_users=12, num_items=10, num_events=50, random_seed=42)
    )
    save_datasets(ds, tmp_path)

    loaded = load_all_datasets(tmp_path)
    assert len(loaded.users) == 12
    assert len(loaded.items) == 10
    assert len(loaded.events) == 50


def test_load_missing_files_raises_file_not_found(tmp_path: Path) -> None:
    """Missing CSV files must raise FileNotFoundError with a clear message."""
    with pytest.raises(FileNotFoundError, match="users file not found"):
        load_users(tmp_path / "users.csv")
    with pytest.raises(FileNotFoundError, match="items file not found"):
        load_items(tmp_path / "items.csv")
    with pytest.raises(FileNotFoundError, match="events file not found"):
        load_events(tmp_path / "events.csv")


def test_load_empty_or_missing_columns_raises_value_error(tmp_path: Path) -> None:
    """Empty CSVs or CSVs missing required columns must raise ValueError."""
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_users(empty_file)

    bad_cols = tmp_path / "bad_items.csv"
    bad_cols.write_text("item_id,title\nI0001,Test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_items(bad_cols)
