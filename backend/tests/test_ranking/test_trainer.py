"""Unit tests for LightGBM LambdaMART query grouping, validation, and training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recommender.ranking.ranking_features import RANKING_FEATURE_COLUMNS
from recommender.ranking.trainer import (
    LambdaMARTConfig,
    prepare_ranking_groups,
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
                elif col.startswith("is_") or col.endswith("_count") or col.endswith("_views") or col.endswith("_carts") or col.endswith("_purchases") or col.endswith("_interactions") or col.endswith("_users") or col.endswith("_products") or col == "num_contributing_sources":
                    row[col] = int(rng.integers(0, 10))
                else:
                    row[col] = float(round(rng.uniform(0.0, 5.0), 4))
            # Make item I000 strongly correlated with high hybrid_score and label=3
            if i == 0:
                row["hybrid_score"] = 0.95
                row["relevance_label"] = 3
            elif i == 1:
                row["hybrid_score"] = 0.60
                row["relevance_label"] = 1
            else:
                row["hybrid_score"] = 0.15
                row["relevance_label"] = 0
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_ranking_groups_counts_and_excludes_id_and_label_features() -> None:
    """Query groups should match user counts and X must exclude user_id, item_id, relevance_label."""
    df = _synthetic_ranking_df(num_users=4, items_per_user=5)
    # Shuffle rows to ensure prepare_ranking_groups sorts contiguously by user_id
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    X, y, groups, sorted_df = prepare_ranking_groups(
        shuffled, RANKING_FEATURE_COLUMNS, dataset_name="test_train"
    )

    assert len(groups) == 4
    assert groups.tolist() == [5, 5, 5, 5]
    assert int(groups.sum()) == len(sorted_df)
    assert list(X.columns) == list(RANKING_FEATURE_COLUMNS)
    assert "user_id" not in X.columns
    assert "item_id" not in X.columns
    assert "relevance_label" not in X.columns
    assert len(y) == 20


def test_prepare_ranking_groups_rejects_tiny_groups_and_invalid_data() -> None:
    """Single-item query groups or NaN features must raise ValueError."""
    df = _synthetic_ranking_df(num_users=2, items_per_user=3)
    # Keep only 1 candidate for U001 -> violates min_group_size=2
    bad_group = df.drop(df[df["user_id"] == "U001"].index[1:]).reset_index(drop=True)
    with pytest.raises(ValueError, match="below minimum required group size"):
        prepare_ranking_groups(bad_group, RANKING_FEATURE_COLUMNS, min_group_size=2)

    bad_nan = df.copy()
    bad_nan.loc[0, "hybrid_score"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        prepare_ranking_groups(bad_nan, RANKING_FEATURE_COLUMNS)


def test_train_lambdamart_smoke_and_artifact_persistence(tmp_path: Path) -> None:
    """Smoke test training, feature importance extraction, and saving all 4 model artifacts."""
    train_df = _synthetic_ranking_df(num_users=10, items_per_user=6, seed=42)
    val_df = _synthetic_ranking_df(num_users=5, items_per_user=6, seed=99)

    cfg = LambdaMARTConfig(
        n_estimators=20,
        early_stopping_rounds=10,
        min_child_samples=5,
        random_state=42,
    )
    artifacts = train_lambdamart_ranker(
        train_df, val_df, RANKING_FEATURE_COLUMNS, config=cfg
    )

    assert artifacts.metadata["objective"] == "lambdarank"
    assert artifacts.metadata["feature_count"] == len(RANKING_FEATURE_COLUMNS)
    assert artifacts.metadata["training_summary"]["rows"] == 60
    assert artifacts.metadata["validation_summary"]["rows"] == 30
    assert len(artifacts.feature_importance_df) == len(RANKING_FEATURE_COLUMNS)

    paths = save_ranking_model_artifacts(artifacts, tmp_path)
    for key in ("model", "metadata", "feature_manifest", "feature_importance"):
        assert paths[key].is_file()
        assert paths[key].stat().st_size > 0


def test_train_script_does_not_reference_test_events() -> None:
    """Verify training module and CLI script never read test_events.parquet."""
    trainer_src = Path(__file__).resolve().parents[2] / "src" / "recommender" / "ranking" / "trainer.py"
    script_src = Path(__file__).resolve().parents[2] / "scripts" / "train_ranker.py"

    assert "test_events.parquet" not in trainer_src.read_text(encoding="utf-8")
    # In train_ranker.py, test_events.parquet appears only in docstring warning, never in code calls
    code_lines = [
        line for line in script_src.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#") and "NEVER" not in line
    ]
    assert not any("test_events.parquet" in line for line in code_lines)
