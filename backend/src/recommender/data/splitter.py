"""Chronological train / validation / test splitting with leakage checks.

Why chronological splitting matters:
    In a real e-commerce system, we train on *past* behavior to predict *future*
    behavior. Randomly shuffling events mixes future purchases into training data
    (data leakage), which makes offline evaluation look artificially high.

Boundary rule for identical timestamps:
    We sort events by UTC timestamp and place cutoffs strictly *between* distinct
    timestamps. Every event sharing the exact same timestamp stays in the same
    split, ensuring:
        max(train.ts) < min(validation.ts)  and  max(validation.ts) < min(test.ts)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for chronologically separated event DataFrames and boundaries."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_end_ts: str
    validation_end_ts: str


def _parse_timestamps_checked(events_df: pd.DataFrame, split_name: str = "events") -> pd.Series:
    """Parse ``ts`` column as UTC datetimes, raising ValueError on missing/invalid values."""
    if "ts" not in events_df.columns:
        raise ValueError(f"{split_name}: missing required 'ts' column.")
    if events_df.empty:
        raise ValueError(f"{split_name}: dataset is empty.")

    parsed = pd.to_datetime(events_df["ts"], errors="coerce", utc=True)
    bad_count = int(parsed.isna().sum())
    if bad_count > 0:
        raise ValueError(
            f"{split_name}: found {bad_count} missing or invalid timestamp values in 'ts'."
        )
    return parsed


def chronological_split(
    events_df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Split interaction events chronologically into train, validation, and test sets.

    Does not modify ``events_df`` in place and never randomly shuffles rows.

    Args:
        events_df: Interaction DataFrame with a valid ``ts`` column.
        train_ratio: Target fraction for training (default 0.70).
        validation_ratio: Target fraction for validation (default 0.15).
        test_ratio: Target fraction for test (default 0.15).

    Returns:
        ``ChronologicalSplit`` containing non-overlapping DataFrames and boundaries.
    """
    if train_ratio <= 0 or validation_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be strictly positive.")
    if abs((train_ratio + validation_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + validation_ratio + test_ratio:.6f}."
        )

    parsed_ts = _parse_timestamps_checked(events_df, split_name="events")

    # Sort deterministically by timestamp without mutating caller's DataFrame
    working = events_df.copy()
    working["_parsed_ts"] = parsed_ts
    sort_cols = ["_parsed_ts"] + [
        c for c in ("user_id", "item_id", "event") if c in working.columns
    ]
    working = working.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Group row counts by unique sorted timestamp so identical timestamps stay together
    ts_counts = working.groupby("_parsed_ts", sort=True).size()
    unique_timestamps = ts_counts.index.to_list()
    if len(unique_timestamps) < 3:
        raise ValueError(
            "Chronological 3-way split requires at least 3 distinct timestamps "
            f"(found {len(unique_timestamps)})."
        )

    cumulative_counts = ts_counts.cumsum().to_list()
    total_rows = len(working)
    train_target = total_rows * train_ratio
    val_target = total_rows * (train_ratio + validation_ratio)

    # Choose the timestamp boundary closest to train_target, leaving >= 2 timestamps for val & test
    max_train_idx = len(unique_timestamps) - 3
    train_idx = min(
        range(0, max_train_idx + 1),
        key=lambda idx: abs(cumulative_counts[idx] - train_target),
    )

    # Choose the validation boundary after train_idx, leaving >= 1 timestamp for test
    max_val_idx = len(unique_timestamps) - 2
    val_idx = min(
        range(train_idx + 1, max_val_idx + 1),
        key=lambda idx: abs(cumulative_counts[idx] - val_target),
    )

    train_cutoff = unique_timestamps[train_idx]
    val_cutoff = unique_timestamps[val_idx]

    train_df = (
        working.loc[working["_parsed_ts"] <= train_cutoff]
        .drop(columns=["_parsed_ts"])
        .reset_index(drop=True)
    )
    val_df = (
        working.loc[
            (working["_parsed_ts"] > train_cutoff) & (working["_parsed_ts"] <= val_cutoff)
        ]
        .drop(columns=["_parsed_ts"])
        .reset_index(drop=True)
    )
    test_df = (
        working.loc[working["_parsed_ts"] > val_cutoff]
        .drop(columns=["_parsed_ts"])
        .reset_index(drop=True)
    )

    verify_no_data_leakage(train_df, val_df, test_df)

    return ChronologicalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        train_end_ts=train_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        validation_end_ts=val_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def verify_no_data_leakage(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Verify strict chronological separation and zero timestamp overlap across splits.

    Raises:
        ValueError: If any split is empty, out of chronological order, or shares
            boundary timestamps with another split.
    """
    train_ts = _parse_timestamps_checked(train_df, split_name="train")
    val_ts = _parse_timestamps_checked(validation_df, split_name="validation")
    test_ts = _parse_timestamps_checked(test_df, split_name="test")

    if train_ts.max() >= val_ts.min():
        raise ValueError(
            "Data leakage detected: training timestamps overlap or exceed validation "
            f"(max train={train_ts.max()}, min validation={val_ts.min()})."
        )

    if val_ts.max() >= test_ts.min():
        raise ValueError(
            "Data leakage detected: validation timestamps overlap or exceed test "
            f"(max validation={val_ts.max()}, min test={test_ts.min()})."
        )
