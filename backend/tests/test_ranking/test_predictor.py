"""Unit tests for stateless LightGBM model loading and inference scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recommender.ranking.predictor import load_ranking_model, predict_ranking_scores
from recommender.ranking.ranking_features import RANKING_FEATURE_COLUMNS
from recommender.ranking.trainer import (
    LambdaMARTConfig,
    save_ranking_model_artifacts,
    train_lambdamart_ranker,
)


def _synthetic_ranking_df(
    num_users: int = 8,
    items_per_user: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for u in range(num_users):
        for i in range(items_per_user):
            row: dict[str, object] = {
                "user_id": f"U{u:03d}",
                "item_id": f"I{i:03d}",
            }
            for col in RANKING_FEATURE_COLUMNS:
                if col == "up_previously_interacted":
                    row[col] = 0
                elif col.startswith("is_") or col.endswith(("_count", "_views", "_carts", "_purchases", "_interactions", "_users", "_products")) or col == "num_contributing_sources":
                    row[col] = int(rng.integers(0, 10))
                else:
                    row[col] = float(round(rng.uniform(0.0, 5.0), 4))
            row["hybrid_score"] = 0.95 if i == 0 else (0.60 if i == 1 else 0.15)
            row["relevance_label"] = 3 if i == 0 else (1 if i == 1 else 0)
            rows.append(row)
    return pd.DataFrame(rows)


def test_save_load_predict_alignment_finiteness_and_sorting(tmp_path: Path) -> None:
    """Reloaded model predictions should match in-memory scores, stay finite, and sort descending."""
    train_df = _synthetic_ranking_df(num_users=10, items_per_user=6, seed=42)
    val_df = _synthetic_ranking_df(num_users=4, items_per_user=6, seed=77)

    cfg = LambdaMARTConfig(n_estimators=15, early_stopping_rounds=10, min_child_samples=5)
    artifacts = train_lambdamart_ranker(train_df, val_df, RANKING_FEATURE_COLUMNS, config=cfg)
    save_ranking_model_artifacts(artifacts, tmp_path)

    loaded = load_ranking_model(tmp_path)
    assert loaded.feature_names == list(RANKING_FEATURE_COLUMNS)

    # Unsorted prediction preserves exact row alignment and matches in-memory booster
    in_mem = artifacts.model.booster_.predict(val_df[list(RANKING_FEATURE_COLUMNS)])
    val_copy = val_df.copy()
    scored_unsorted = predict_ranking_scores(val_df, loaded, sort_descending=False)
    pd.testing.assert_frame_equal(val_df, val_copy)  # Caller DataFrame untouched

    assert scored_unsorted.shape[0] == len(val_df)
    assert np.isfinite(scored_unsorted["ranking_score"]).all()
    assert np.allclose(in_mem, scored_unsorted["ranking_score"].to_numpy(), atol=1e-7)
    assert scored_unsorted["item_id"].tolist() == val_df["item_id"].tolist()

    # Sorted prediction orders descending by ranking_score within each user_id
    scored_sorted = predict_ranking_scores(val_df, loaded, sort_descending=True)
    for _, group in scored_sorted.groupby("user_id", sort=False):
        assert group["ranking_score"].is_monotonic_decreasing


def test_predictor_rejects_missing_features_and_nan_values(tmp_path: Path) -> None:
    """Missing feature columns or NaN inputs must raise ValueError at inference time."""
    train_df = _synthetic_ranking_df(num_users=8, items_per_user=5, seed=42)
    val_df = _synthetic_ranking_df(num_users=3, items_per_user=5, seed=11)

    cfg = LambdaMARTConfig(n_estimators=10, early_stopping_rounds=5, min_child_samples=5)
    artifacts = train_lambdamart_ranker(train_df, val_df, RANKING_FEATURE_COLUMNS, config=cfg)
    save_ranking_model_artifacts(artifacts, tmp_path)
    loaded = load_ranking_model(tmp_path)

    missing_col = val_df.drop(columns=["hybrid_score"])
    with pytest.raises(ValueError, match="missing required model features"):
        predict_ranking_scores(missing_col, loaded)

    nan_input = val_df.copy()
    nan_input.loc[0, "item_price"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        predict_ranking_scores(nan_input, loaded)
