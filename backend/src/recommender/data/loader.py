"""Simple, safe CSV loading utilities for users, items, and events datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from recommender.config.constants import (
    EVENTS_REQUIRED_COLUMNS,
    ITEMS_REQUIRED_COLUMNS,
    USERS_REQUIRED_COLUMNS,
)


@dataclass(frozen=True)
class LoadedDatasets:
    """Container holding loaded users, items, and events DataFrames."""

    users: pd.DataFrame
    items: pd.DataFrame
    events: pd.DataFrame


def _load_csv_checked(
    file_path: Path | str,
    required_columns: tuple[str, ...],
    dataset_name: str,
    dtype_overrides: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Read a CSV file with clear errors for missing, empty, or malformed files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{dataset_name} file not found: '{path}'.")
    if not path.is_file():
        raise ValueError(f"{dataset_name} path is not a file: '{path}'.")

    try:
        df = pd.read_csv(
            path,
            dtype=dtype_overrides,
            keep_default_na=True,
        )
    except EmptyDataError as exc:
        raise ValueError(f"{dataset_name} file is empty: '{path}'.") from exc
    except ParserError as exc:
        raise ValueError(f"{dataset_name} file is malformed CSV: '{path}'.") from exc

    if df.empty:
        raise ValueError(f"{dataset_name} file contains no data rows: '{path}'.")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{dataset_name} file '{path}' is missing required columns: {missing_cols}."
        )

    return df


def load_users(file_path: Path | str) -> pd.DataFrame:
    """Load ``users.csv`` into a Pandas DataFrame."""
    return _load_csv_checked(
        file_path=file_path,
        required_columns=USERS_REQUIRED_COLUMNS,
        dataset_name="users",
        dtype_overrides={
            "user_id": "string",
            "age_group": "string",
            "location": "string",
            "registration_date": "string",
        },
    )


def load_items(file_path: Path | str) -> pd.DataFrame:
    """Load ``items.csv`` into a Pandas DataFrame."""
    return _load_csv_checked(
        file_path=file_path,
        required_columns=ITEMS_REQUIRED_COLUMNS,
        dataset_name="items",
        dtype_overrides={
            "item_id": "string",
            "title": "string",
            "category": "string",
            "brand": "string",
            "desc_text": "string",
            "tags": "string",
        },
    )


def load_events(file_path: Path | str) -> pd.DataFrame:
    """Load ``events.csv`` into a Pandas DataFrame."""
    return _load_csv_checked(
        file_path=file_path,
        required_columns=EVENTS_REQUIRED_COLUMNS,
        dataset_name="events",
        dtype_overrides={
            "user_id": "string",
            "item_id": "string",
            "event": "string",
            "ts": "string",
        },
    )


def load_all_datasets(data_dir: Path | str) -> LoadedDatasets:
    """Load users.csv, items.csv, and events.csv from a directory."""
    directory = Path(data_dir)
    return LoadedDatasets(
        users=load_users(directory / "users.csv"),
        items=load_items(directory / "items.csv"),
        events=load_events(directory / "events.csv"),
    )
