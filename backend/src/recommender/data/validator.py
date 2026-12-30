"""Schema, integrity, and quality validation for users, items, and events.

Validation never silently deletes invalid rows; it collects clear, actionable
error messages so callers can inspect or fail fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from recommender.config.constants import (
    EVENTS_REQUIRED_COLUMNS,
    ITEMS_REQUIRED_COLUMNS,
    SUPPORTED_EVENT_TYPES,
    USERS_REQUIRED_COLUMNS,
)


class DataValidationError(ValueError):
    """Raised when one or more dataset validation checks fail."""


@dataclass
class ValidationResult:
    """Structured outcome of a dataset validation check."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when zero validation errors were recorded."""
        return len(self.errors) == 0

    def merge(self, other: ValidationResult) -> None:
        """Append errors and warnings from another ValidationResult."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def raise_if_invalid(self) -> None:
        """Raise DataValidationError with all messages if validation failed."""
        if not self.is_valid:
            joined = "; ".join(self.errors)
            raise DataValidationError(f"Dataset validation failed: {joined}")


def _is_missing_or_blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def validate_users(users_df: pd.DataFrame) -> ValidationResult:
    """Validate users DataFrame schema, uniqueness, and registration dates."""
    result = ValidationResult()

    missing_cols = [c for c in USERS_REQUIRED_COLUMNS if c not in users_df.columns]
    if missing_cols:
        result.errors.append(f"users: missing required columns {missing_cols}.")
        return result

    if users_df.empty:
        result.errors.append("users: dataset is empty.")
        return result

    missing_ids = int(_is_missing_or_blank(users_df["user_id"]).sum())
    if missing_ids > 0:
        result.errors.append(f"users: found {missing_ids} missing or blank user_id values.")

    duplicate_ids = int(users_df["user_id"].dropna().duplicated().sum())
    if duplicate_ids > 0:
        result.errors.append(f"users: found {duplicate_ids} duplicate user_id values.")

    parsed_dates = pd.to_datetime(users_df["registration_date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates > 0:
        result.errors.append(
            f"users: found {invalid_dates} invalid registration_date values."
        )

    return result


def validate_items(items_df: pd.DataFrame) -> ValidationResult:
    """Validate product catalog schema, uniqueness, positive prices, and text fields."""
    result = ValidationResult()

    missing_cols = [c for c in ITEMS_REQUIRED_COLUMNS if c not in items_df.columns]
    if missing_cols:
        result.errors.append(f"items: missing required columns {missing_cols}.")
        return result

    if items_df.empty:
        result.errors.append("items: dataset is empty.")
        return result

    missing_ids = int(_is_missing_or_blank(items_df["item_id"]).sum())
    if missing_ids > 0:
        result.errors.append(f"items: found {missing_ids} missing or blank item_id values.")

    duplicate_ids = int(items_df["item_id"].dropna().duplicated().sum())
    if duplicate_ids > 0:
        result.errors.append(f"items: found {duplicate_ids} duplicate item_id values.")

    for col in ("title", "category", "brand"):
        bad_count = int(_is_missing_or_blank(items_df[col]).sum())
        if bad_count > 0:
            result.errors.append(f"items: found {bad_count} missing or blank '{col}' values.")

    numeric_prices = pd.to_numeric(items_df["price"], errors="coerce")
    non_numeric_prices = int(numeric_prices.isna().sum())
    if non_numeric_prices > 0:
        result.errors.append(
            f"items: found {non_numeric_prices} missing or non-numeric price values."
        )
    non_positive_prices = int((numeric_prices.dropna() <= 0).sum())
    if non_positive_prices > 0:
        result.errors.append(
            f"items: found {non_positive_prices} non-positive price values (must be > 0)."
        )

    # Consistent text field checks: tags must be present; missing desc_text is flagged as a warning
    missing_tags = int(_is_missing_or_blank(items_df["tags"]).sum())
    if missing_tags > 0:
        result.errors.append(f"items: found {missing_tags} missing or blank 'tags' values.")

    missing_desc = int(_is_missing_or_blank(items_df["desc_text"]).sum())
    if missing_desc > 0:
        result.warnings.append(
            f"items: found {missing_desc} empty 'desc_text' values (will be treated as empty string downstream)."
        )

    return result


def validate_events(
    events_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    items_df: pd.DataFrame | None = None,
    *,
    allow_exact_duplicates: bool = False,
) -> ValidationResult:
    """Validate interaction events schema, event types, timestamps, references, and duplicates.

    Duplicate rule:
        Exact duplicate rows sharing identical ``(user_id, item_id, event, ts)``
        are reported as validation errors when ``allow_exact_duplicates=False``
        (default) and never silently deleted.
    """
    result = ValidationResult()

    missing_cols = [c for c in EVENTS_REQUIRED_COLUMNS if c not in events_df.columns]
    if missing_cols:
        result.errors.append(f"events: missing required columns {missing_cols}.")
        return result

    if events_df.empty:
        result.errors.append("events: dataset is empty.")
        return result

    for col in ("user_id", "item_id"):
        bad_count = int(_is_missing_or_blank(events_df[col]).sum())
        if bad_count > 0:
            result.errors.append(f"events: found {bad_count} missing or blank '{col}' values.")

    invalid_events_mask = ~events_df["event"].isin(SUPPORTED_EVENT_TYPES)
    invalid_event_count = int(invalid_events_mask.sum())
    if invalid_event_count > 0:
        bad_values = sorted(events_df.loc[invalid_events_mask, "event"].dropna().astype(str).unique().tolist())
        result.errors.append(
            f"events: found {invalid_event_count} unsupported event values {bad_values}. "
            f"Allowed: {list(SUPPORTED_EVENT_TYPES)}."
        )

    parsed_ts = pd.to_datetime(events_df["ts"], errors="coerce", utc=True)
    invalid_ts = int(parsed_ts.isna().sum())
    if invalid_ts > 0:
        result.errors.append(f"events: found {invalid_ts} invalid timestamp ('ts') values.")

    if users_df is not None and "user_id" in users_df.columns:
        valid_users = set(users_df["user_id"].dropna().astype(str))
        unknown_users = int(
            (~events_df["user_id"].dropna().astype(str).isin(valid_users)).sum()
        )
        if unknown_users > 0:
            result.errors.append(
                f"events: found {unknown_users} rows referencing unknown user_id values."
            )

    if items_df is not None and "item_id" in items_df.columns:
        valid_items = set(items_df["item_id"].dropna().astype(str))
        unknown_items = int(
            (~events_df["item_id"].dropna().astype(str).isin(valid_items)).sum()
        )
        if unknown_items > 0:
            result.errors.append(
                f"events: found {unknown_items} rows referencing unknown item_id values."
            )

    exact_dupes = int(
        events_df.duplicated(subset=["user_id", "item_id", "event", "ts"]).sum()
    )
    if exact_dupes > 0:
        msg = (
            f"events: found {exact_dupes} exact duplicate (user_id, item_id, event, ts) records."
        )
        if allow_exact_duplicates:
            result.warnings.append(msg)
        else:
            result.errors.append(msg)

    return result


def validate_all(
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    events_df: pd.DataFrame,
    *,
    allow_exact_duplicates: bool = False,
) -> ValidationResult:
    """Run validation across users, items, and events together."""
    combined = ValidationResult()
    combined.merge(validate_users(users_df))
    combined.merge(validate_items(items_df))
    combined.merge(
        validate_events(
            events_df,
            users_df=users_df,
            items_df=items_df,
            allow_exact_duplicates=allow_exact_duplicates,
        )
    )
    return combined
