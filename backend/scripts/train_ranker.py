"""CLI script for Phase 12: train LightGBM LambdaMART ranker and verify inference reload.

Reads ONLY:
    - artifacts/features/ranking_feature_manifest.json
    - artifacts/features/ranking_train.parquet
    - artifacts/features/ranking_validation.parquet

NEVER reads or touches test_events.parquet.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_ranker.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from recommender.config.settings import get_settings
from recommender.ranking.predictor import load_ranking_model, predict_ranking_scores
from recommender.ranking.trainer import (
    LambdaMARTConfig,
    save_ranking_model_artifacts,
    train_lambdamart_ranker,
)
from recommender.utils.logging import configure_logging


def main() -> None:
    """Train LightGBM LambdaMART, save artifacts, and verify reload & reproducibility."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    manifest_path = settings.features_dir / "ranking_feature_manifest.json"
    train_path = settings.features_dir / "ranking_train.parquet"
    val_path = settings.features_dir / "ranking_validation.parquet"

    for path in (manifest_path, train_path, val_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required Phase 11 artifact missing: '{path}'. "
                "Run backend/scripts/build_ranking_dataset.py first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_names: list[str] = [str(col) for col in manifest["feature_names"]]

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    config = LambdaMARTConfig(random_state=settings.random_seed)
    logger.info(
        "Training LightGBM LambdaMART (%d features, train=%d rows, val=%d rows, seed=%d)...",
        len(feature_names),
        len(train_df),
        len(val_df),
        config.random_state,
    )

    artifacts = train_lambdamart_ranker(
        train_df, val_df, feature_names, config=config
    )
    saved_paths = save_ranking_model_artifacts(artifacts, settings.models_dir)

    # Reload via separate inference module and verify exact prediction match & reproducibility
    loaded_model = load_ranking_model(settings.models_dir)
    assert loaded_model.feature_names == feature_names

    in_mem_scores = np.asarray(
        artifacts.model.booster_.predict(val_df[feature_names]), dtype=np.float64
    )
    pred_run1 = predict_ranking_scores(val_df, loaded_model, sort_descending=False)
    pred_run2 = predict_ranking_scores(val_df, loaded_model, sort_descending=False)

    assert np.allclose(in_mem_scores, pred_run1["ranking_score"].to_numpy(), atol=1e-7)
    assert np.array_equal(
        pred_run1["ranking_score"].to_numpy(), pred_run2["ranking_score"].to_numpy()
    )

    sorted_sample = predict_ranking_scores(
        val_df.loc[val_df["user_id"] == val_df["user_id"].iloc[0]],
        loaded_model,
        sort_descending=True,
    )
    assert sorted_sample["ranking_score"].is_monotonic_decreasing

    meta = artifacts.metadata
    print("\n=== Phase 12: LightGBM LambdaMART Training Summary ===")
    print(f"Model type:             {meta['model_type']}")
    print(f"Objective:              {meta['objective']}")
    print(f"LightGBM version:       {meta['lightgbm_version']}")
    print(f"Features used:          {meta['feature_count']}")
    print(f"Best iteration:         {meta['best_iteration']} / {config.n_estimators}")
    print(
        f"Training summary:       rows={meta['training_summary']['rows']}, "
        f"groups={meta['training_summary']['query_groups']}, "
        f"metrics={meta['training_summary']['metrics_at_best_iteration']}"
    )
    print(
        f"Validation summary:     rows={meta['validation_summary']['rows']}, "
        f"groups={meta['validation_summary']['query_groups']}, "
        f"metrics={meta['validation_summary']['metrics_at_best_iteration']}"
    )
    print("Prediction checks:      finite=True | reload_match=True | reproducible=True | sorted=True")
    print("\n--- Top 10 Features by Gain Importance ---")
    for row in artifacts.feature_importance_df.head(10).itertuples(index=False):
        print(
            f"  {row.feature_name:<34s} gain={row.gain_importance:10.4f} "
            f"({row.gain_share:6.1%}) | splits={row.split_importance}"
        )
    print("\n--- Saved Model Artifacts (artifacts/models/) ---")
    for name, path in saved_paths.items():
        print(f"  - {name:<20s}: {path.name} ({path.stat().st_size} bytes)")

    logger.info("Phase 12 training, persistence, and reload verification completed cleanly.")


if __name__ == "__main__":
    main()
