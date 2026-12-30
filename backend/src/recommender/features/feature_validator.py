"""Validation checks for generated user, product, and interaction feature tables.

Validation never silently removes invalid records; it returns a clear
``ValidationResult`` listing every error discovered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender.data.validator import ValidationResult
from recommender.features.interaction_features import INTERACTION_FEATURE_COLUMNS
from recommender.features.item_features import ITEM_FEATURE_COLUMNS
from recommender.features.user_features import USER_FEATURE_COLUMNS


def _is_missing_or_blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def _check_non_negative_int_column(
    df: pd.DataFrame,
    col: str,
    table_name: str,
    result: ValidationResult,
) -> None:
    numeric = pd.to_numeric(df[col], errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric).all():
        result.errors.append(f"{table_name}: column '{col}' contains missing or non-finite values.")
        return
    if (numeric < 0).any():
        result.errors.append(f"{table_name}: column '{col}' contains negative values.")
    if not np.all(numeric == np.floor(numeric)):
        result.errors.append(f"{table_name}: column '{col}' must contain integer values.")


def _check_non_negative_float_column(
    df: pd.DataFrame,
    col: str,
    table_name: str,
    result: ValidationResult,
) -> None:
    numeric = pd.to_numeric(df[col], errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric).all():
        result.errors.append(f"{table_name}: column '{col}' contains missing or non-finite values.")
        return
    if (numeric < 0).any():
        result.errors.append(f"{table_name}: column '{col}' contains negative values.")


def validate_user_features(
    user_features_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
) -> ValidationResult:
    """Validate user_features schema, uniqueness, non-negative counts, and catalog coverage."""
    result = ValidationResult()

    missing_cols = [c for c in USER_FEATURE_COLUMNS if c not in user_features_df.columns]
    if missing_cols:
        result.errors.append(f"user_features: missing required columns {missing_cols}.")
        return result
    if user_features_df.empty:
        result.errors.append("user_features: table is empty.")
        return result

    if _is_missing_or_blank(user_features_df["user_id"]).any():
        result.errors.append("user_features: contains missing or blank user_id values.")
    dupes = int(user_features_df["user_id"].dropna().duplicated().sum())
    if dupes > 0:
        result.errors.append(f"user_features: found {dupes} duplicate user_id values.")

    for cat_col in ("age_group", "location"):
        missing_cat = int(_is_missing_or_blank(user_features_df[cat_col]).sum())
        if missing_cat > 0:
            result.errors.append(
                f"user_features: found {missing_cat} missing or blank '{cat_col}' values."
            )

    for int_col in (
        "account_age_days",
        "total_interactions",
        "unique_products_interacted",
        "total_views",
        "total_carts",
        "total_purchases",
    ):
        _check_non_negative_int_column(user_features_df, int_col, "user_features", result)

    _check_non_negative_float_column(
        user_features_df, "average_interaction_strength", "user_features", result
    )

    if users_df is not None and "user_id" in users_df.columns:
        expected_users = set(users_df["user_id"].dropna().astype(str))
        actual_users = set(user_features_df["user_id"].dropna().astype(str))
        missing_users = expected_users - actual_users
        if missing_users:
            result.errors.append(
                f"user_features: missing {len(missing_users)} users from original catalog."
            )

    return result


def validate_item_features(
    item_features_df: pd.DataFrame,
    items_df: pd.DataFrame | None = None,
) -> ValidationResult:
    """Validate item_features schema, uniqueness, positive prices, counts, and catalog coverage."""
    result = ValidationResult()

    missing_cols = [c for c in ITEM_FEATURE_COLUMNS if c not in item_features_df.columns]
    if missing_cols:
        result.errors.append(f"item_features: missing required columns {missing_cols}.")
        return result
    if item_features_df.empty:
        result.errors.append("item_features: table is empty.")
        return result

    if _is_missing_or_blank(item_features_df["item_id"]).any():
        result.errors.append("item_features: contains missing or blank item_id values.")
    dupes = int(item_features_df["item_id"].dropna().duplicated().sum())
    if dupes > 0:
        result.errors.append(f"item_features: found {dupes} duplicate item_id values.")

    for cat_col in ("title", "category", "brand", "tags"):
        missing_cat = int(_is_missing_or_blank(item_features_df[cat_col]).sum())
        if missing_cat > 0:
            result.errors.append(
                f"item_features: found {missing_cat} missing or blank '{cat_col}' values."
            )

    prices = pd.to_numeric(item_features_df["price"], errors="coerce")
    if prices.isna().any() or not np.isfinite(prices).all():
        result.errors.append("item_features: column 'price' contains missing or non-finite values.")
    elif (prices <= 0).any():
        result.errors.append("item_features: column 'price' contains non-positive values (must be > 0).")

    for int_col in (
        "total_interactions",
        "unique_users",
        "total_views",
        "total_carts",
        "total_purchases",
    ):
        _check_non_negative_int_column(item_features_df, int_col, "item_features", result)

    _check_non_negative_float_column(
        item_features_df, "average_interaction_strength", "item_features", result
    )

    if items_df is not None and "item_id" in items_df.columns:
        expected_items = set(items_df["item_id"].dropna().astype(str))
        actual_items = set(item_features_df["item_id"].dropna().astype(str))
        missing_items = expected_items - actual_items
        if missing_items:
            result.errors.append(
                f"item_features: missing {len(missing_items)} products from original catalog."
            )

    return result


def validate_interaction_features(
    interaction_features_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    items_df: pd.DataFrame | None = None,
) -> ValidationResult:
    """Validate user-product interaction feature table uniqueness, counts, and timestamps."""
    result = ValidationResult()

    missing_cols = [
        c for c in INTERACTION_FEATURE_COLUMNS if c not in interaction_features_df.columns
    ]
    if missing_cols:
        result.errors.append(f"interaction_features: missing required columns {missing_cols}.")
        return result
    if interaction_features_df.empty:
        result.errors.append("interaction_features: table is empty.")
        return result

    for col in ("user_id", "item_id"):
        if _is_missing_or_blank(interaction_features_df[col]).any():
            result.errors.append(f"interaction_features: contains missing or blank '{col}' values.")

    pair_dupes = int(interaction_features_df.duplicated(subset=["user_id", "item_id"]).sum())
    if pair_dupes > 0:
        result.errors.append(
            f"interaction_features: found {pair_dupes} duplicate (user_id, item_id) pairs."
        )

    for int_col in ("interaction_count", "view_count", "cart_count", "purchase_count"):
        _check_non_negative_int_column(
            interaction_features_df, int_col, "interaction_features", result
        )

    _check_non_negative_float_column(
        interaction_features_df, "interaction_strength", "interaction_features", result
    )

    parsed_ts = pd.to_datetime(
        interaction_features_df["last_interaction_timestamp"], errors="coerce", utc=True
    )
    if parsed_ts.isna().any():
        result.errors.append(
            "interaction_features: contains invalid 'last_interaction_timestamp' values."
        )

    if users_df is not None and "user_id" in users_df.columns:
        valid_users = set(users_df["user_id"].dropna().astype(str))
        unknown_u = int(
            (~interaction_features_df["user_id"].dropna().astype(str).isin(valid_users)).sum()
        )
        if unknown_u > 0:
            result.errors.append(
                f"interaction_features: found {unknown_u} unknown user_id references."
            )

    if items_df is not None and "item_id" in items_df.columns:
        valid_items = set(items_df["item_id"].dropna().astype(str))
        unknown_i = int(
            (~interaction_features_df["item_id"].dropna().astype(str).isin(valid_items)).sum()
        )
        if unknown_i > 0:
            result.errors.append(
                f"interaction_features: found {unknown_i} unknown item_id references."
            )

    return result


def validate_all_features(
    user_features_df: pd.DataFrame,
    item_features_df: pd.DataFrame,
    interaction_features_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    items_df: pd.DataFrame | None = None,
) -> ValidationResult:
    """Validate all three feature tables together."""
    combined = ValidationResult()
    combined.merge(validate_user_features(user_features_df, users_df=users_df))
    combined.merge(validate_item_features(item_features_df, items_df=items_df))
    combined.merge(
        validate_interaction_features(
            interaction_features_df, users_df=users_df, items_df=items_df
        )
    )
    return combined
