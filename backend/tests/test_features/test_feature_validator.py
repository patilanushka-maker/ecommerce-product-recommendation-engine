"""Unit tests for feature table validation rules."""

from __future__ import annotations

import pandas as pd

from recommender.features.feature_validator import (
    validate_all_features,
    validate_interaction_features,
    validate_item_features,
    validate_user_features,
)
from recommender.features.interaction_features import build_interaction_features
from recommender.features.item_features import build_item_features
from recommender.features.user_features import build_user_features


def _valid_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.DataFrame(
        {
            "user_id": ["U1", "U2"],
            "age_group": ["25-34", "18-24"],
            "location": ["Mumbai", "Delhi"],
            "registration_date": ["2024-12-01", "2024-12-10"],
        }
    )
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2"],
            "title": ["Headphones", "Sneakers"],
            "category": ["Electronics", "Fashion"],
            "brand": ["Voltix", "Veloce"],
            "price": [99.99, 59.50],
            "desc_text": ["Desc 1", "Desc 2"],
            "tags": ["audio", "shoes"],
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["U1", "U1"],
            "item_id": ["I1", "I1"],
            "event": ["view", "purchase"],
            "ts": ["2025-01-01T10:00:00Z", "2025-01-01T10:10:00Z"],
        }
    )
    uf = build_user_features(users, events)
    itf = build_item_features(items, events)
    inf = build_interaction_features(events)
    return users, items, uf, itf, inf


def test_validate_all_features_passes_on_valid_tables() -> None:
    """Cleanly built feature tables must pass all validation checks."""
    users, items, uf, itf, inf = _valid_tables()
    result = validate_all_features(uf, itf, inf, users_df=users, items_df=items)
    assert result.is_valid
    assert result.errors == []


def test_validate_user_features_catches_dupes_negatives_and_missing_catalog_users() -> None:
    """Duplicate user_id, negative counts, and missing catalog users must fail."""
    users, _, uf, _, _ = _valid_tables()
    bad_uf = uf.copy()
    bad_uf.loc[1, "user_id"] = "U1"  # duplicates U1 and drops U2 from catalog
    bad_uf.loc[0, "total_views"] = -2

    result = validate_user_features(bad_uf, users_df=users)
    assert not result.is_valid
    assert any("duplicate user_id" in e for e in result.errors)
    assert any("negative values" in e for e in result.errors)
    assert any("missing 1 users" in e for e in result.errors)


def test_validate_item_features_catches_bad_price_and_missing_category() -> None:
    """Non-positive price, duplicate item_id, and blank category must fail."""
    _, items, _, itf, _ = _valid_tables()
    bad_itf = itf.copy()
    bad_itf.loc[0, "price"] = 0.0
    bad_itf.loc[1, "category"] = ""
    bad_itf.loc[1, "item_id"] = "I1"

    result = validate_item_features(bad_itf, items_df=items)
    assert not result.is_valid
    assert any("non-positive" in e for e in result.errors)
    assert any("'category'" in e for e in result.errors)
    assert any("duplicate item_id" in e for e in result.errors)


def test_validate_interaction_features_catches_duplicate_pairs_and_bad_timestamp() -> None:
    """Duplicate (user_id, item_id) pairs and invalid timestamps must fail without silent deletion."""
    users, items, _, _, inf = _valid_tables()
    bad_inf = pd.concat([inf, inf.iloc[[0]]], ignore_index=True)
    bad_inf.loc[1, "last_interaction_timestamp"] = "not-a-ts"

    result = validate_interaction_features(bad_inf, users_df=users, items_df=items)
    assert not result.is_valid
    assert len(bad_inf) == 2  # Never silently deleted
    assert any("duplicate (user_id, item_id)" in e for e in result.errors)
    assert any("last_interaction_timestamp" in e for e in result.errors)
