"""Unit tests for dataset validation rules."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.data.generator import SyntheticDataConfig, generate_synthetic_datasets
from recommender.data.validator import (
    DataValidationError,
    validate_all,
    validate_events,
    validate_items,
    validate_users,
)


def _sample_valid_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ds = generate_synthetic_datasets(
        SyntheticDataConfig(num_users=15, num_items=15, num_events=60, random_seed=42)
    )
    return ds.users.copy(), ds.items.copy(), ds.events.copy()


def test_validate_all_passes_on_valid_data() -> None:
    """Clean synthetic data should pass all validation checks."""
    users, items, events = _sample_valid_data()
    result = validate_all(users, items, events)
    assert result.is_valid
    assert result.errors == []


def test_validate_users_catches_duplicates_and_bad_dates() -> None:
    """Duplicate user_id and invalid registration_date must be reported."""
    users, _, _ = _sample_valid_data()
    users.loc[1, "user_id"] = users.loc[0, "user_id"]
    users.loc[2, "registration_date"] = "not-a-date"

    result = validate_users(users)
    assert not result.is_valid
    assert any("duplicate user_id" in err for err in result.errors)
    assert any("invalid registration_date" in err for err in result.errors)


def test_validate_items_catches_duplicate_ids_and_non_positive_prices() -> None:
    """Duplicate item_id and non-positive or non-numeric prices must fail validation."""
    _, items, _ = _sample_valid_data()
    items.loc[1, "item_id"] = items.loc[0, "item_id"]
    items.loc[2, "price"] = -10.5
    items.loc[3, "title"] = ""

    result = validate_items(items)
    assert not result.is_valid
    assert any("duplicate item_id" in err for err in result.errors)
    assert any("non-positive price" in err for err in result.errors)
    assert any("'title'" in err for err in result.errors)


def test_validate_events_catches_invalid_event_timestamp_references_and_dupes() -> None:
    """Invalid events, timestamps, unknown IDs, and exact duplicates must fail without silent deletion."""
    users, items, events = _sample_valid_data()
    original_len = len(events)

    events.loc[0, "event"] = "wishlist"
    events.loc[1, "ts"] = "bad-timestamp"
    events.loc[2, "user_id"] = "U9999"
    events.loc[3, "item_id"] = "I9999"
    # Append an exact duplicate of row 5
    events = pd.concat([events, events.iloc[[5]]], ignore_index=True)

    result = validate_events(events, users_df=users, items_df=items)
    assert not result.is_valid
    assert len(events) == original_len + 1  # Validator must never silently delete rows
    assert any("unsupported event" in err for err in result.errors)
    assert any("invalid timestamp" in err for err in result.errors)
    assert any("unknown user_id" in err for err in result.errors)
    assert any("unknown item_id" in err for err in result.errors)
    assert any("exact duplicate" in err for err in result.errors)

    with pytest.raises(DataValidationError):
        result.raise_if_invalid()
