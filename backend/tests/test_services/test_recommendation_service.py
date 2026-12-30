"""Comprehensive unit and integration tests for Phase 14 RecommendationService."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recommender.candidates.cooccurrence import build_item_cooccurrence
from recommender.candidates.faiss_index import build_faiss_index
from recommender.candidates.popularity import compute_product_popularity
from recommender.candidates.vector_projection import l2_normalize_vectors
from recommender.features.interaction_features import build_interaction_features
from recommender.postprocessing import (
    POSTPROCESSED_COLUMNS,
    SCORE_TYPE_LIGHTGBM,
    SCORE_TYPE_POPULARITY,
)
from recommender.ranking.predictor import LoadedRankingModel, load_ranking_model
from recommender.ranking.ranking_features import RANKING_FEATURE_COLUMNS
from recommender.ranking.trainer import (
    LambdaMARTConfig,
    save_ranking_model_artifacts,
    train_lambdamart_ranker,
)
from recommender.services import RecommendationResponse, RecommendationService


def _build_synthetic_service(tmp_path: Path) -> tuple[RecommendationService, pd.DataFrame, pd.DataFrame]:
    """Create a self-contained RecommendationService using synthetic data and a tiny trained booster."""
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4", "I5", "I6"],
            "title": ["Headphones", "Speaker", "Keyboard", "Jacket", "Sneakers", "Yoga Mat"],
            "category": ["Electronics", "Electronics", "Electronics", "Fashion", "Fashion", "Sports"],
            "brand": ["Voltix", "Auralis", "NovaTech", "Veloce", "LoomCraft", "ApexFit"],
            "price": [99.0, 79.0, 129.0, 89.0, 69.0, 39.0],
            "desc_text": ["d1", "d2", "d3", "d4", "d5", "d6"],
            "tags": ["audio", "audio", "tech", "apparel", "shoes", "fitness"],
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U2", "U3", "U3"],
            "item_id": ["I1", "I4", "I1", "I2", "I3", "I5", "I6"],
            "event": ["purchase", "view", "view", "purchase", "cart", "purchase", "purchase"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-02T10:00:00Z",
                "2025-01-03T10:00:00Z",
                "2025-01-04T10:00:00Z",
                "2025-01-05T10:00:00Z",
                "2025-01-06T10:00:00Z",
                "2025-01-07T10:00:00Z",
            ],
        }
    )

    interactions = build_interaction_features(events)
    cooc = build_item_cooccurrence(interactions, max_neighbors=5)
    content_sim = pd.DataFrame(
        {
            "item_id": ["I1", "I1", "I4"],
            "related_item_id": ["I2", "I3", "I5"],
            "similarity_score": [0.9, 0.7, 0.8],
        }
    )
    vecs = l2_normalize_vectors(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.4, 0.0],
                [0.8, 0.6, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.9, 0.4],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    faiss_bundle = build_faiss_index(vecs, ["I1", "I2", "I3", "I4", "I5", "I6"])
    pop = compute_product_popularity(items, events)

    # Train a tiny LightGBM LambdaMART model on exact 28 features
    rng = np.random.default_rng(42)
    rows = []
    for u in range(8):
        for idx in range(5):
            row: dict[str, object] = {"user_id": f"TU{u}", "item_id": f"TI{idx}"}
            for col in RANKING_FEATURE_COLUMNS:
                row[col] = 0 if col == "up_previously_interacted" else float(rng.uniform(0, 3))
            row["hybrid_score"] = 0.9 if idx == 0 else 0.2
            row["relevance_label"] = 3 if idx == 0 else 0
            rows.append(row)
    tiny_train = pd.DataFrame(rows[:30])
    tiny_val = pd.DataFrame(rows[30:])
    trained = train_lambdamart_ranker(
        tiny_train,
        tiny_val,
        RANKING_FEATURE_COLUMNS,
        config=LambdaMARTConfig(n_estimators=10, early_stopping_rounds=5, min_child_samples=3),
    )
    save_ranking_model_artifacts(trained, tmp_path / "models")
    loaded_model = load_ranking_model(tmp_path / "models")

    service = RecommendationService(
        items_df=items,
        loaded_model=loaded_model,
        history_events_df=events,
        history_interactions_df=interactions,
        cooccurrence_df=cooc,
        content_similarity_df=content_sim,
        faiss_bundle=faiss_bundle,
        popularity_df=pop,
        default_top_n=4,
        default_max_per_category=2,
    )
    return service, items, events


def test_warm_user_end_to_end_determinism_seen_exclusion_and_diversity(tmp_path: Path) -> None:
    """Warm user U1 gets deterministic, unseen, diversified, LightGBM-scored recommendations."""
    service, _, _ = _build_synthetic_service(tmp_path)

    res1 = service.recommend_with_details("U1", top_n=4, max_per_category=2)
    res2 = service.recommend_with_details("U1", top_n=4, max_per_category=2)

    assert isinstance(res1, RecommendationResponse)
    assert res1.user_id == "U1"
    assert not res1.is_cold_start
    assert res1.candidate_count > 0
    assert res1.latency_ms >= 0.0

    df = res1.recommendations
    pd.testing.assert_frame_equal(df, res2.recommendations)
    assert tuple(df.columns) == POSTPROCESSED_COLUMNS
    assert len(df) <= 4
    assert df["item_id"].is_unique
    # U1 saw I1 and I4 -> must be excluded
    assert "I1" not in set(df["item_id"])
    assert "I4" not in set(df["item_id"])
    # Category diversity cap respected
    assert int(df["category"].value_counts().max()) <= 2
    # Score semantics preserved
    lgb_rows = df.loc[df["score_type"] == SCORE_TYPE_LIGHTGBM]
    assert not lgb_rows.empty
    assert lgb_rows["ranking_score"].notna().all()
    assert lgb_rows["fallback_score"].isna().all()


def test_cold_start_unknown_user_and_empty_history_override(tmp_path: Path) -> None:
    """Cold-start, unknown users, and explicit empty history snapshots are handled cleanly."""
    service, _, _ = _build_synthetic_service(tmp_path)

    unknown = service.recommend_with_details("U_UNKNOWN", top_n=3, max_per_category=2)
    assert unknown.is_cold_start
    assert len(unknown.recommendations) == 3
    assert int(unknown.recommendations["category"].value_counts().max()) <= 2

    # Explicit empty history override treats even U1 as cold-start
    empty_hist = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
    cold_override = service.recommend_with_details(
        "U1", top_n=3, max_per_category=2, history_events_df=empty_hist
    )
    assert cold_override.is_cold_start
    assert len(cold_override.recommendations) == 3


def test_empty_candidates_and_popularity_fallback_score_semantics(tmp_path: Path) -> None:
    """When candidate pool is smaller than top_n, popularity fallback fills remaining slots with separated scores."""
    service, _, _ = _build_synthetic_service(tmp_path)

    # Force candidate_pool_size=1 so only 1 LightGBM candidate is scored and remaining slots use fallback
    res = service.recommend_with_details(
        "U1", top_n=4, max_per_category=2, candidate_pool_size=1
    )
    df = res.recommendations
    assert len(df) == 4
    # Primary LightGBM item first, popularity fallback items after
    assert df.iloc[0]["score_type"] == SCORE_TYPE_LIGHTGBM
    assert pd.notna(df.iloc[0]["ranking_score"])
    assert pd.isna(df.iloc[0]["fallback_score"])

    fallback_rows = df.loc[df["score_type"] == SCORE_TYPE_POPULARITY]
    if not fallback_rows.empty:
        assert fallback_rows["ranking_score"].isna().all()
        assert fallback_rows["fallback_score"].notna().all()


def test_missing_model_invalid_schema_and_invalid_inputs_raise(tmp_path: Path) -> None:
    """Missing artifacts, invalid feature schema, and bad inputs must raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        RecommendationService.from_artifacts(models_dir=tmp_path / "missing_models")

    service, items, _ = _build_synthetic_service(tmp_path)

    # Invalid model feature schema rejected at initialization
    bad_model = LoadedRankingModel(
        booster=service.loaded_model.booster,
        feature_names=["unsupported_feature"],
        metadata={},
    )
    with pytest.raises(ValueError, match="unsupported ranking features"):
        RecommendationService(items_df=items, loaded_model=bad_model)

    # Invalid runtime inputs
    with pytest.raises(ValueError, match="user_id"):
        service.recommend("   ")
    with pytest.raises(ValueError, match="top_n"):
        service.recommend("U1", top_n=0)
    with pytest.raises(ValueError, match="max_per_category"):
        service.recommend("U1", max_per_category=0)


def test_service_source_does_not_access_test_period_or_offline_ranking_files() -> None:
    """RecommendationService must never read test_events.parquet or offline ranking Parquet files."""
    svc_src = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "recommender"
        / "services"
        / "recommendation_service.py"
    )
    code_lines = [
        line
        for line in svc_src.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#")
        and "Never" not in line
        and "never" not in line
    ]
    joined = "\n".join(code_lines)
    assert "test_events.parquet" not in joined
    assert "ranking_train.parquet" not in joined
    assert "ranking_validation.parquet" not in joined


def test_from_artifacts_reuses_single_loaded_model_on_real_project_artifacts() -> None:
    """Loading from saved Phase 1–12 artifacts works end-to-end and reuses the loaded booster."""
    service = RecommendationService.from_artifacts()
    assert service.loaded_model.feature_names == list(RANKING_FEATURE_COLUMNS)

    booster_ref = service.loaded_model.booster
    warm = service.recommend_with_details("U0001", top_n=5, max_per_category=3)
    cold = service.recommend_with_details("U0081", top_n=5, max_per_category=3)
    unknown = service.recommend_with_details("U9999", top_n=5, max_per_category=3)

    assert service.loaded_model.booster is booster_ref  # Reused without reloading
    assert not warm.is_cold_start and len(warm.recommendations) == 5
    assert cold.is_cold_start and len(cold.recommendations) == 5
    assert unknown.is_cold_start and len(unknown.recommendations) == 5
