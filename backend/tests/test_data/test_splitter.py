"""Unit tests for chronological splitting and data leakage checks."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.data.splitter import chronological_split, verify_no_data_leakage


def _ordered_events(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [f"U{(i % 5) + 1}" for i in range(n)],
            "item_id": [f"I{(i % 4) + 1}" for i in range(n)],
            "event": ["view"] * n,
            "ts": [f"2025-01-{i + 1:02d}T12:00:00Z" for i in range(n)],
        }
    )


def test_chronological_split_ordering_proportions_and_no_overlap() -> None:
    """Split should preserve chronological order, target ratios, and zero overlap."""
    raw = _ordered_events(20)
    # Reverse input order to confirm splitter sorts chronologically without shuffling
    unsorted = raw.iloc[::-1].reset_index(drop=True)
    unsorted_copy = unsorted.copy()

    split = chronological_split(unsorted, train_ratio=0.70, validation_ratio=0.15, test_ratio=0.15)

    # Original input must not be mutated
    pd.testing.assert_frame_equal(unsorted, unsorted_copy)

    assert len(split.train) + len(split.validation) + len(split.test) == 20
    assert len(split.train) == 14  # 70%
    assert len(split.validation) == 3  # 15%
    assert len(split.test) == 3  # 15%

    assert split.train["ts"].max() < split.validation["ts"].min()
    assert split.validation["ts"].max() < split.test["ts"].min()

    # No timestamp overlap between any pair of splits
    train_ts = set(split.train["ts"])
    val_ts = set(split.validation["ts"])
    test_ts = set(split.test["ts"])
    assert train_ts.isdisjoint(val_ts)
    assert val_ts.isdisjoint(test_ts)
    assert train_ts.isdisjoint(test_ts)


def test_identical_timestamps_stay_together_in_same_split() -> None:
    """Events with identical timestamps must never be split across different datasets."""
    df = pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(10)],
            "item_id": [f"I{i}" for i in range(10)],
            "event": ["view"] * 10,
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-02T10:00:00Z",
                "2025-01-03T10:00:00Z",
                "2025-01-04T10:00:00Z",
                "2025-01-05T10:00:00Z",
                # Three identical timestamps right around the 70% boundary
                "2025-01-06T10:00:00Z",
                "2025-01-06T10:00:00Z",
                "2025-01-06T10:00:00Z",
                "2025-01-07T10:00:00Z",
                "2025-01-08T10:00:00Z",
            ],
        }
    )

    split = chronological_split(df, train_ratio=0.70, validation_ratio=0.15, test_ratio=0.15)
    ts_boundary = "2025-01-06T10:00:00Z"

    in_train = (split.train["ts"] == ts_boundary).sum()
    in_val = (split.validation["ts"] == ts_boundary).sum()
    in_test = (split.test["ts"] == ts_boundary).sum()

    # All 3 rows sharing ts_boundary must land together in exactly one split
    assert sorted([int(in_train), int(in_val), int(in_test)]) == [0, 0, 3]


def test_verify_no_data_leakage_detects_overlap_and_reverse_order() -> None:
    """verify_no_data_leakage must raise ValueError when timestamps leak across splits."""
    train = pd.DataFrame({"ts": ["2025-01-01T00:00:00Z", "2025-01-05T00:00:00Z"]})
    val = pd.DataFrame({"ts": ["2025-01-04T00:00:00Z", "2025-01-06T00:00:00Z"]})
    test = pd.DataFrame({"ts": ["2025-01-07T00:00:00Z"]})

    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_data_leakage(train, val, test)


def test_empty_and_missing_timestamps_raise_value_error() -> None:
    """Empty datasets, missing timestamps, and invalid timestamps must raise ValueError."""
    empty = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
    with pytest.raises(ValueError, match="empty"):
        chronological_split(empty)

    bad_ts = _ordered_events(10)
    bad_ts.loc[3, "ts"] = None
    with pytest.raises(ValueError, match="missing or invalid timestamp"):
        chronological_split(bad_ts)

    no_ts_col = pd.DataFrame({"user_id": ["U1"], "item_id": ["I1"], "event": ["view"]})
    with pytest.raises(ValueError, match="missing required 'ts' column"):
        chronological_split(no_ts_col)
