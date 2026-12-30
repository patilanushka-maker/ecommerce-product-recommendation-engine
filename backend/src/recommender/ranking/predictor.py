"""Stateless LightGBM LambdaMART model loading and inference scoring.

Contains zero training or dataset-splitting logic. Validates candidate feature
columns against the saved ``feature_manifest.json`` before calling the booster.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LoadedRankingModel:
    """Loaded LightGBM booster paired with its validated feature schema and metadata."""

    booster: lgb.Booster
    feature_names: list[str]
    metadata: dict[str, Any]


def load_ranking_model(models_dir: Path | str) -> LoadedRankingModel:
    """Load persisted LightGBM model, feature manifest, and metadata from ``models_dir``."""
    directory = Path(models_dir)
    model_path = directory / "lambdamart_model.txt"
    manifest_path = directory / "feature_manifest.json"
    metadata_path = directory / "lambdamart_metadata.json"

    for path in (model_path, manifest_path):
        if not path.exists():
            raise FileNotFoundError(f"Required ranking model artifact not found: '{path}'.")

    booster = lgb.Booster(model_file=str(model_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )

    feature_names = [str(name) for name in manifest["feature_names"]]
    if booster.num_feature() != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: booster expects {booster.num_feature()} features, "
            f"but feature_manifest lists {len(feature_names)}."
        )

    return LoadedRankingModel(
        booster=booster,
        feature_names=feature_names,
        metadata=metadata,
    )


def predict_ranking_scores(
    candidates_df: pd.DataFrame,
    loaded_model: LoadedRankingModel,
    *,
    score_column: str = "ranking_score",
    sort_descending: bool = True,
) -> pd.DataFrame:
    """Score candidate rows using a loaded LightGBM LambdaMART booster.

    Preserves row alignment, validates finite numeric inputs and outputs, and
    optionally sorts candidates deterministically by descending predicted score.
    Never mutates ``candidates_df`` in place.
    """
    missing_features = [
        col for col in loaded_model.feature_names if col not in candidates_df.columns
    ]
    if missing_features:
        raise ValueError(
            f"candidates_df is missing required model features: {missing_features}."
        )

    result = candidates_df.copy()
    if result.empty:
        result[score_column] = pd.Series(dtype="float64")
        return result

    X = result[loaded_model.feature_names]
    for col in loaded_model.feature_names:
        if not pd.api.types.is_numeric_dtype(X[col]):
            raise ValueError(
                f"Feature '{col}' must be numeric for prediction, got '{X[col].dtype}'."
            )

    X_arr = X.to_numpy(dtype=float, copy=False)
    if np.isnan(X_arr).any() or np.isinf(X_arr).any():
        raise ValueError("Candidate features contain NaN or infinite values.")

    scores = np.asarray(loaded_model.booster.predict(X), dtype=np.float64)
    if scores.shape != (len(result),):
        raise RuntimeError(
            f"Unexpected prediction shape {scores.shape}; expected ({len(result)},)."
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("Model produced non-finite ranking predictions.")

    result[score_column] = scores

    if sort_descending:
        sort_cols: list[str] = []
        ascending: list[bool] = []
        if "user_id" in result.columns:
            sort_cols.append("user_id")
            ascending.append(True)
        sort_cols.append(score_column)
        ascending.append(False)
        if "item_id" in result.columns:
            sort_cols.append("item_id")
            ascending.append(True)
        result = result.sort_values(
            by=sort_cols, ascending=ascending, kind="mergesort"
        ).reset_index(drop=True)

    return result
