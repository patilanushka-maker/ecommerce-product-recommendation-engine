"""Unit tests for user feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.features.user_features import USER_FEATURE_COLUMNS, build_user_features


def _manual_users() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["U1", "U2", "U3"],
            "age_group": ["25-34", "18-24", "35-44"],
            "location": ["Mumbai", "Delhi", "Pune"],
            "registration_date": ["2024-12-01", "2024-12-15", "2024-12-20"],
        }
    )


def _manual_train_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U2"],
            "item_id": ["I1", "I1", "I2", "I3"],
            "event": ["view", "cart", "purchase", "view"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-02T12:00:00Z",
                "2025-01-05T08:00:00Z",
            ],
        }
    )


def test_build_user_features_calculations_and_cold_start() -> None:
    """Active user counts/averages and cold-start user zeros should be exact."""
    users = _manual_users()
    events = _manual_train_events()
    users_copy = users.copy()
    events_copy = events.copy()

    result = build_user_features(users, events)

    # Raw input DataFrames must remain unchanged
    pd.testing.assert_frame_equal(users, users_copy)
    pd.testing.assert_frame_equal(events, events_copy)

    assert tuple(result.columns) == USER_FEATURE_COLUMNS
    assert len(result) == 3  # U3 (cold-start) preserved

    indexed = result.set_index("user_id")

    # Reference date defaults to max train ts = 2025-01-05
    assert indexed.loc["U1", "account_age_days"] == 35  # 2024-12-01 -> 2025-01-05
    assert indexed.loc["U1", "total_interactions"] == 3
    assert indexed.loc["U1", "unique_products_interacted"] == 2
    assert indexed.loc["U1", "total_views"] == 1
    assert indexed.loc["U1", "total_carts"] == 1
    assert indexed.loc["U1", "total_purchases"] == 1
    # (1 + 3 + 5) / 3 = 3.0
    assert indexed.loc["U1", "average_interaction_strength"] == pytest.approx(3.0)

    # Cold-start user U3 must have all zeros
    assert indexed.loc["U3", "total_interactions"] == 0
    assert indexed.loc["U3", "unique_products_interacted"] == 0
    assert indexed.loc["U3", "total_views"] == 0
    assert indexed.loc["U3", "total_carts"] == 0
    assert indexed.loc["U3", "total_purchases"] == 0
    assert indexed.loc["U3", "average_interaction_strength"] == pytest.approx(0.0)


def test_build_user_features_excludes_future_events() -> None:
    """Passing training-only events must exclude any validation/test interactions."""
    users = _manual_users()
    train_only = _manual_train_events()
    features = build_user_features(users, train_only).set_index("user_id")
    # U3 has no events in train_only even if U3 appeared in future splits
    assert features.loc["U3", "total_interactions"] == 0


def test_build_user_features_empty_users_raises() -> None:
    """Empty users catalog must raise ValueError."""
    empty_users = pd.DataFrame(columns=["user_id", "age_group", "location", "registration_date"])
    with pytest.raises(ValueError, match="empty"):
        build_user_features(empty_users, _manual_train_events())
