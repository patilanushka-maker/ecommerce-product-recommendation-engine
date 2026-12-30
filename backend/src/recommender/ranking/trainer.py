"""LightGBM LambdaMART ranking model training and artifact persistence.

Training logic is kept strictly separate from inference (see ``predictor.py``).
Only the 28 numerical ranking features from Phase 11 are passed to LightGBM;
``user_id``, ``item_id``, and ``relevance_label`` are never used as model features.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from recommender.ranking.feature_validator import LABEL_COLUMN, validate_ranking_dataset
from recommender.utils.paths import ensure_directory


@dataclass(frozen=True)
class LambdaMARTConfig:
    """Sensible, conservative initial hyperparameters for LightGBM LambdaMART."""

    objective: str = "lambdarank"
    metric: str = "ndcg"
    eval_at: tuple[int, ...] = (5, 10)
    boosting_type: str = "gbdt"
    learning_rate: float = 0.05
    num_leaves: int = 15
    max_depth: int = 5
    min_child_samples: int = 20
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    n_estimators: int = 200
    early_stopping_rounds: int = 30
    random_state: int = 42
    min_group_size: int = 2

    def __post_init__(self) -> None:
        if self.objective != "lambdarank":
            raise ValueError(f"Expected objective='lambdarank', got '{self.objective}'.")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.num_leaves < 2:
            raise ValueError("num_leaves must be >= 2.")
        if self.min_group_size < 2:
            raise ValueError("min_group_size must be >= 2 for pairwise ranking.")


@dataclass(frozen=True)
class TrainingArtifacts:
    """Bundle returned after training a LightGBM LambdaMART model."""

    model: lgb.LGBMRanker
    feature_names: list[str]
    config: LambdaMARTConfig
    metadata: dict[str, Any]
    feature_importance_df: pd.DataFrame


def prepare_ranking_groups(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    dataset_name: str = "dataset",
    min_group_size: int = 2,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, pd.DataFrame]:
    """Validate and group a ranking DataFrame by ``user_id`` for LightGBM.

    Returns:
        ``(X, y, group_sizes, sorted_df)`` where ``X`` contains strictly
        ``feature_columns``, ``y`` is the integer ``relevance_label`` series,
        and ``group_sizes`` sums exactly to ``len(sorted_df)``.
    """
    if min_group_size < 2:
        raise ValueError(f"min_group_size must be >= 2, got {min_group_size}.")

    validate_ranking_dataset(
        df,
        feature_columns=feature_columns,
        dataset_name=dataset_name,
    ).raise_if_invalid()

    # Sort deterministically by user_id so each user's candidate rows are contiguous
    sort_cols = ["user_id"] + (["item_id"] if "item_id" in df.columns else [])
    sorted_df = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

    group_sizes = sorted_df.groupby("user_id", sort=False).size().to_numpy(dtype=int)
    if len(group_sizes) == 0:
        raise ValueError(f"{dataset_name}: no query groups found.")
    if int(group_sizes.sum()) != len(sorted_df):
        raise ValueError(
            f"{dataset_name}: sum of group sizes ({int(group_sizes.sum())}) "
            f"does not match row count ({len(sorted_df)})."
        )
    if int(group_sizes.min()) < min_group_size:
        raise ValueError(
            f"{dataset_name}: found query group with size {int(group_sizes.min())}, "
            f"below minimum required group size {min_group_size}."
        )

    X = sorted_df[list(feature_columns)].copy()
    y = sorted_df[LABEL_COLUMN].astype(int).copy()
    return X, y, group_sizes, sorted_df


def _label_distribution(y: pd.Series) -> dict[str, int]:
    counts = y.value_counts().sort_index()
    return {str(int(k)): int(v) for k, v in counts.items()}


def extract_feature_importance(
    model: lgb.LGBMRanker,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Extract gain and split feature importances sorted descending by gain."""
    booster = model.booster_
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")

    total_gain = float(np.sum(gains))
    rows = []
    for name, gain, split in zip(feature_names, gains, splits):
        gain_val = float(gain)
        rows.append(
            {
                "feature_name": str(name),
                "gain_importance": round(gain_val, 6),
                "gain_share": round(gain_val / total_gain, 6) if total_gain > 0 else 0.0,
                "split_importance": int(split),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            by=["gain_importance", "split_importance", "feature_name"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def train_lambdamart_ranker(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    config: LambdaMARTConfig | None = None,
) -> TrainingArtifacts:
    """Train a LightGBM LambdaMART ranker on ``train_df`` with early stopping on ``val_df``."""
    cfg = config or LambdaMARTConfig()
    feat_list = list(feature_columns)

    # Verify train and validation share identical feature schemas before training
    validate_ranking_dataset(
        val_df,
        feature_columns=feat_list,
        reference_feature_columns=feat_list,
        dataset_name="ranking_validation",
    ).raise_if_invalid()

    X_train, y_train, train_groups, _ = prepare_ranking_groups(
        train_df,
        feat_list,
        dataset_name="ranking_train",
        min_group_size=cfg.min_group_size,
    )
    X_val, y_val, val_groups, _ = prepare_ranking_groups(
        val_df,
        feat_list,
        dataset_name="ranking_validation",
        min_group_size=cfg.min_group_size,
    )

    model = lgb.LGBMRanker(
        objective=cfg.objective,
        metric=cfg.metric,
        boosting_type=cfg.boosting_type,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        max_depth=cfg.max_depth,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=cfg.subsample_freq,
        colsample_bytree=cfg.colsample_bytree,
        n_estimators=cfg.n_estimators,
        random_state=cfg.random_state,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )

    callbacks = [
        lgb.early_stopping(
            stopping_rounds=cfg.early_stopping_rounds,
            first_metric_only=False,
            verbose=False,
        )
    ]

    model.fit(
        X_train,
        y_train,
        group=train_groups,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_group=[train_groups, val_groups],
        eval_names=["train", "validation"],
        eval_at=list(cfg.eval_at),
        callbacks=callbacks,
    )

    best_iter = int(model.best_iteration_ or cfg.n_estimators)
    evals = model.evals_result_ or {}
    train_metrics = {
        metric_name: round(float(values[best_iter - 1]), 6)
        for metric_name, values in evals.get("train", {}).items()
    }
    val_metrics = {
        metric_name: round(float(values[best_iter - 1]), 6)
        for metric_name, values in evals.get("validation", {}).items()
    }

    importance_df = extract_feature_importance(model, feat_list)

    metadata: dict[str, Any] = {
        "model_type": "LightGBM LGBMRanker (LambdaMART)",
        "objective": cfg.objective,
        "lightgbm_version": lgb.__version__,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_count": len(feat_list),
        "feature_names": feat_list,
        "feature_dtypes": {col: str(X_train[col].dtype) for col in feat_list},
        "hyperparameters": asdict(cfg),
        "random_seed": cfg.random_state,
        "training_summary": {
            "rows": int(len(X_train)),
            "query_groups": int(len(train_groups)),
            "min_group_size": int(train_groups.min()),
            "max_group_size": int(train_groups.max()),
            "label_distribution": _label_distribution(y_train),
            "metrics_at_best_iteration": train_metrics,
        },
        "validation_summary": {
            "rows": int(len(X_val)),
            "query_groups": int(len(val_groups)),
            "min_group_size": int(val_groups.min()),
            "max_group_size": int(val_groups.max()),
            "label_distribution": _label_distribution(y_val),
            "metrics_at_best_iteration": val_metrics,
        },
        "best_iteration": best_iter,
    }

    return TrainingArtifacts(
        model=model,
        feature_names=feat_list,
        config=cfg,
        metadata=metadata,
        feature_importance_df=importance_df,
    )


def save_ranking_model_artifacts(
    artifacts: TrainingArtifacts,
    models_dir: Path | str,
) -> dict[str, Path]:
    """Persist trained LightGBM booster, metadata, feature manifest, and importance report."""
    out = ensure_directory(Path(models_dir))
    paths = {
        "model": out / "lambdamart_model.txt",
        "metadata": out / "lambdamart_metadata.json",
        "feature_manifest": out / "feature_manifest.json",
        "feature_importance": out / "feature_importance.json",
    }

    artifacts.model.booster_.save_model(str(paths["model"]))

    metadata_with_path = dict(artifacts.metadata)
    metadata_with_path["model_artifact_path"] = str(paths["model"].name)
    paths["metadata"].write_text(json.dumps(metadata_with_path, indent=2), encoding="utf-8")

    manifest_payload = {
        "feature_count": len(artifacts.feature_names),
        "feature_names": artifacts.feature_names,
        "feature_dtypes": artifacts.metadata.get("feature_dtypes", {}),
        "model_artifact": paths["model"].name,
        "objective": artifacts.config.objective,
        "random_seed": artifacts.config.random_state,
    }
    paths["feature_manifest"].write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )

    importance_payload = {
        "model_artifact": paths["model"].name,
        "best_iteration": artifacts.metadata.get("best_iteration"),
        "features": artifacts.feature_importance_df.to_dict(orient="records"),
    }
    paths["feature_importance"].write_text(
        json.dumps(importance_payload, indent=2), encoding="utf-8"
    )

    return paths
