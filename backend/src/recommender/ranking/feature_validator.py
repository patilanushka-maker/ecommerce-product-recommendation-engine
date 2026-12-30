"""Validation checks for LightGBM-ready ranking datasets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from recommender.data.validator import ValidationResult
from recommender.ranking.labels import VALID_RELEVANCE_LABELS
from recommender.ranking.ranking_features import IDENTIFIER_COLUMNS, RANKING_FEATURE_COLUMNS

LABEL_COLUMN = "relevance_label"


def validate_ranking_dataset(
    df: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = RANKING_FEATURE_COLUMNS,
    reference_feature_columns: Sequence[str] | None = None,
    dataset_name: str = "ranking_dataset",
    disallow_seen_items: bool = True,
) -> ValidationResult:
    """Validate identifiers, numeric features, finiteness, duplicates, labels, and schema match."""
    result = ValidationResult()

    if df.empty:
        result.errors.append(f"{dataset_name}: dataset is empty.")
        return result

    if LABEL_COLUMN in feature_columns:
        result.errors.append(
            f"{dataset_name}: '{LABEL_COLUMN}' must not be included in feature_columns."
        )

    if reference_feature_columns is not None and list(feature_columns) != list(
        reference_feature_columns
    ):
        result.errors.append(
            f"{dataset_name}: feature columns do not match reference feature schema."
        )

    required = list(IDENTIFIER_COLUMNS) + list(feature_columns) + [LABEL_COLUMN]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        result.errors.append(f"{dataset_name}: missing required columns {missing_cols}.")
        return result

    # Identifier checks
    for id_col in IDENTIFIER_COLUMNS:
        missing_id = int((df[id_col].isna() | (df[id_col].astype(str).str.strip() == "")).sum())
        if missing_id > 0:
            result.errors.append(
                f"{dataset_name}: found {missing_id} missing or blank '{id_col}' values."
            )

    # Duplicate (user_id, item_id) rows within queries
    dup_pairs = int(df.duplicated(subset=["user_id", "item_id"]).sum())
    if dup_pairs > 0:
        result.errors.append(
            f"{dataset_name}: found {dup_pairs} duplicate (user_id, item_id) rows."
        )

    # Feature type, missing, and infinity checks
    for col in feature_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            result.errors.append(
                f"{dataset_name}: feature '{col}' must be numeric, got dtype '{df[col].dtype}'."
            )
            continue
        series_vals = df[col].to_numpy(dtype=float, copy=False)
        nan_count = int(np.isnan(series_vals).sum())
        inf_count = int(np.isinf(series_vals).sum())
        if nan_count > 0:
            result.errors.append(f"{dataset_name}: feature '{col}' has {nan_count} NaN values.")
        if inf_count > 0:
            result.errors.append(
                f"{dataset_name}: feature '{col}' has {inf_count} infinite values."
            )

    # Relevance label checks
    if df[LABEL_COLUMN].isna().any():
        result.errors.append(f"{dataset_name}: '{LABEL_COLUMN}' contains missing values.")
    else:
        invalid_labels = sorted(
            set(df[LABEL_COLUMN].unique().tolist()) - set(VALID_RELEVANCE_LABELS)
        )
        if invalid_labels:
            result.errors.append(
                f"{dataset_name}: '{LABEL_COLUMN}' contains invalid values {invalid_labels}. "
                f"Allowed: {list(VALID_RELEVANCE_LABELS)}."
            )

    # Seen-item guard for generated candidates
    if disallow_seen_items and "up_previously_interacted" in df.columns:
        seen_count = int((df["up_previously_interacted"] > 0).sum())
        if seen_count > 0:
            result.errors.append(
                f"{dataset_name}: found {seen_count} previously interacted items in candidate rows."
            )

    return result
