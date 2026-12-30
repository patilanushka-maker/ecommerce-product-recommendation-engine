"""Unit tests for ranking dataset validation rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender.ranking.feature_validator import validate_ranking_dataset
from recommender.ranking.ranking_features import IDENTIFIER_COLUMNS, RANKING_FEATURE_COLUMNS


def _valid_ranking_df() -> pd.DataFrame:
    data: dict[str, list[object]] = {
        "user_id": ["U1", "U1"],
        "item_id": ["I1", "I2"],
    }
    for col in RANKING_FEATURE_COLUMNS:
        data[col] = [0.0, 0.0]
    data["relevance_label"] = [0, 3]
    return pd.DataFrame(data)


def test_validate_ranking_dataset_passes_on_valid_data() -> None:
    """Clean ranking dataset should pass all checks."""
    df = _valid_ranking_df()
    res = validate_ranking_dataset(
        df,
        feature_columns=RANKING_FEATURE_COLUMNS,
        reference_feature_columns=RANKING_FEATURE_COLUMNS,
    )
    assert res.is_valid
    assert res.errors == []


def test_validate_ranking_dataset_catches_nan_inf_dups_bad_labels_and_seen_items() -> None:
    """NaN, Inf, duplicate pairs, invalid labels, and seen items must all be caught."""
    df = _valid_ranking_df()
    df.loc[0, "hybrid_score"] = np.nan
    df.loc[1, "item_price"] = np.inf
    df.loc[1, "relevance_label"] = 9
    df.loc[0, "up_previously_interacted"] = 1
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    res = validate_ranking_dataset(df)
    assert not res.is_valid
    assert any("NaN" in e for e in res.errors)
    assert any("infinite" in e for e in res.errors)
    assert any("duplicate (user_id, item_id)" in e for e in res.errors)
    assert any("invalid values" in e for e in res.errors)
    assert any("previously interacted" in e for e in res.errors)


def test_validate_ranking_dataset_empty_and_schema_mismatch() -> None:
    """Empty dataset and mismatched reference feature schema must fail validation."""
    empty = pd.DataFrame(columns=list(IDENTIFIER_COLUMNS) + list(RANKING_FEATURE_COLUMNS) + ["relevance_label"])
    assert not validate_ranking_dataset(empty).is_valid

    df = _valid_ranking_df()
    mismatch = validate_ranking_dataset(
        df,
        feature_columns=RANKING_FEATURE_COLUMNS,
        reference_feature_columns=RANKING_FEATURE_COLUMNS[:-1],
    )
    assert not mismatch.is_valid
    assert any("do not match reference feature schema" in e for e in mismatch.errors)
