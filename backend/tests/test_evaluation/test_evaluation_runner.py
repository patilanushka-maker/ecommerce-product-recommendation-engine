"""Integration and strict leakage-prevention tests for Phase 18 evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from recommender.evaluation import evaluation_runner
from recommender.evaluation.evaluation_report import save_evaluation_artifacts
from recommender.evaluation.evaluation_runner import (
    STRATEGY_HYBRID,
    STRATEGY_LIGHTGBM,
    STRATEGY_POPULARITY,
    evaluate_strategies,
    generate_hybrid_baseline_recommendations,
    generate_lightgbm_recommendations,
    generate_popularity_baseline_recommendations,
)
from recommender.ranking import ranking_features as ranking_features_mod
from recommender.ranking import trainer as trainer_mod
from recommender.services import recommendation_service as service_mod
from recommender.services.recommendation_service import RecommendationService


def test_warm_and_cold_segments_determinism_and_artifact_saving(tmp_path: Path) -> None:
    items_df = pd.DataFrame(
        [
            {"item_id": "I1", "category": "Books"},
            {"item_id": "I2", "category": "Sports"},
            {"item_id": "I3", "category": "Electronics"},
        ]
    )
    test_events = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "I1", "event": "purchase", "ts": "2025-03-20T00:00:00Z"},
            {"user_id": "U2", "item_id": "I2", "event": "view", "ts": "2025-03-21T00:00:00Z"},
        ]
    )
    generators = {
        "dummy_strategy": lambda uid: ["I1", "I2"] if uid == "U1" else ["I2", "I3"],
    }

    metrics1, user_df1, stats1 = evaluate_strategies(
        eval_user_ids=["U1", "U2", "U3"],
        warm_user_ids=["U1", "U3"],
        items_df=items_df,
        test_events_df=test_events,
        historical_cutoff_ts="2025-03-04T10:31:57Z",
        strategy_generators=generators,
        ks=(2,),
    )
    metrics2, user_df2, _ = evaluate_strategies(
        eval_user_ids=["U1", "U2", "U3"],
        warm_user_ids=["U1", "U3"],
        items_df=items_df,
        test_events_df=test_events,
        historical_cutoff_ts="2025-03-04T10:31:57Z",
        strategy_generators=generators,
        ks=(2,),
    )

    assert metrics1 == metrics2
    pd.testing.assert_frame_equal(user_df1, user_df2)
    assert stats1["evaluated_users_warm"] == 2
    assert stats1["evaluated_users_cold_start"] == 1
    assert metrics1["strategies"]["dummy_strategy"]["segments"]["warm"]["users_with_relevant_items"]["ndcg_at_2"] == 1.0
    assert metrics1["strategies"]["dummy_strategy"]["segments"]["cold_start"]["users_with_relevant_items"]["ndcg_at_2"] == 1.0

    saved = save_evaluation_artifacts(
        tmp_path,
        metrics_payload=metrics1,
        metadata_payload={"test": True},
        user_results_df=user_df1,
    )
    for path in saved.values():
        assert path.exists()

    # Verify strict JSON contains no NaN/Infinity
    raw_json = Path(saved["evaluation_metrics_json"]).read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    loaded = json.loads(raw_json)
    assert loaded == metrics1


def test_leakage_prevention_monkeypatch_guards_all_recommendation_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicitly fail if test-period timestamps ever enter candidate gen, features, popularity, or training."""
    service = RecommendationService.from_artifacts()
    cutoff_dt = pd.to_datetime(service.history_events_df["ts"].max(), utc=True)

    # 1. Model training must NEVER be called during evaluation
    def _forbid_training(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Model training was unexpectedly called during offline evaluation!")

    monkeypatch.setattr(trainer_mod, "train_lambdamart_ranker", _forbid_training)

    # 2. Wrap build_ranking_features to assert no test-period timestamps appear
    orig_build_features = service_mod.build_ranking_features
    observed_feature_calls = 0

    def _checked_build_features(candidates_df, history_events_df, items_df, **kwargs):
        nonlocal observed_feature_calls
        observed_feature_calls += 1
        if not history_events_df.empty and "ts" in history_events_df.columns:
            max_ts = pd.to_datetime(history_events_df["ts"], utc=True).max()
            assert max_ts <= cutoff_dt, f"Leakage: feature builder received future ts {max_ts}"
        return orig_build_features(candidates_df, history_events_df, items_df, **kwargs)

    monkeypatch.setattr(service_mod, "build_ranking_features", _checked_build_features)
    monkeypatch.setattr(ranking_features_mod, "build_ranking_features", _checked_build_features)

    # 3. Wrap hybrid & popularity candidate generators to verify only historical interactions are passed
    orig_hybrid = evaluation_runner.generate_hybrid_candidates
    orig_service_hybrid = service_mod.generate_hybrid_candidates
    orig_pop = evaluation_runner.generate_popularity_candidates

    hist_pairs = set(
        zip(
            service.history_interactions_df["user_id"].astype(str),
            service.history_interactions_df["item_id"].astype(str),
        )
    )

    def _assert_historical_interactions(df: pd.DataFrame | None) -> None:
        if df is None or df.empty:
            return
        pairs = set(zip(df["user_id"].astype(str), df["item_id"].astype(str)))
        assert pairs.issubset(hist_pairs), "Leakage: candidate generator received non-historical pairs!"

    def _checked_hybrid(*args, **kwargs):
        _assert_historical_interactions(kwargs.get("train_interactions_df"))
        return orig_hybrid(*args, **kwargs)

    def _checked_service_hybrid(*args, **kwargs):
        _assert_historical_interactions(kwargs.get("train_interactions_df"))
        return orig_service_hybrid(*args, **kwargs)

    def _checked_pop(*args, **kwargs):
        _assert_historical_interactions(kwargs.get("train_interactions_df"))
        return orig_pop(*args, **kwargs)

    monkeypatch.setattr(evaluation_runner, "generate_hybrid_candidates", _checked_hybrid)
    monkeypatch.setattr(service_mod, "generate_hybrid_candidates", _checked_service_hybrid)
    monkeypatch.setattr(evaluation_runner, "generate_popularity_candidates", _checked_pop)

    # Run all three strategies on a warm user (U0001) and a cold-start user (U0081)
    test_events = pd.DataFrame(
        [
            {"user_id": "U0001", "item_id": "I0005", "event": "purchase", "ts": "2025-03-25T12:00:00Z"},
            {"user_id": "U0081", "item_id": "I0010", "event": "view", "ts": "2025-03-26T12:00:00Z"},
        ]
    )

    strategy_generators = {
        STRATEGY_POPULARITY: lambda uid: generate_popularity_baseline_recommendations(
            uid, service, top_n=10, max_per_category=3
        ),
        STRATEGY_HYBRID: lambda uid: generate_hybrid_baseline_recommendations(
            uid, service, top_n=10, max_per_category=3
        ),
        STRATEGY_LIGHTGBM: lambda uid: generate_lightgbm_recommendations(
            uid, service, top_n=10, max_per_category=3
        ),
    }

    metrics, user_df, _ = evaluate_strategies(
        eval_user_ids=["U0001", "U0081"],
        warm_user_ids=sorted(service.history_events_df["user_id"].astype(str).unique().tolist()),
        items_df=service.items_df,
        test_events_df=test_events,
        historical_cutoff_ts=str(service.history_events_df["ts"].max()),
        strategy_generators=strategy_generators,
        ks=(5, 10),
    )

    assert observed_feature_calls == 2
    assert set(metrics["strategies"].keys()) == {
        STRATEGY_POPULARITY,
        STRATEGY_HYBRID,
        STRATEGY_LIGHTGBM,
    }
    assert len(user_df) == 6  # 3 strategies * 2 users


def test_excluded_seen_items_do_not_reduce_recall_or_map_and_all_strategies_share_truth() -> None:
    items_df = pd.DataFrame(
        [
            {"item_id": "I_SEEN", "category": "Books"},
            {"item_id": "I_UNSEEN", "category": "Sports"},
            {"item_id": "I_OTHER", "category": "Electronics"},
        ]
    )
    test_events = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "I_SEEN", "event": "purchase", "ts": "2025-03-20T00:00:00Z"},
            {"user_id": "U1", "item_id": "I_UNSEEN", "event": "view", "ts": "2025-03-20T01:00:00Z"},
            {"user_id": "U1", "item_id": "I_UNSEEN", "event": "cart", "ts": "2025-03-20T02:00:00Z"},
        ]
    )
    original_snapshot = test_events.copy(deep=True)

    # Both strategies recommend the single eligible unseen item at rank 1
    generators = {
        "strat_a": lambda uid: ["I_UNSEEN", "I_OTHER"],
        "strat_b": lambda uid: ["I_UNSEEN", "I_OTHER"],
    }

    metrics, user_df, stats = evaluate_strategies(
        eval_user_ids=["U1"],
        warm_user_ids=["U1"],
        items_df=items_df,
        test_events_df=test_events,
        historical_cutoff_ts="2025-03-04T10:31:57Z",
        strategy_generators=generators,
        seen_user_item_pairs={("U1", "I_SEEN")},
        ks=(2,),
    )

    pd.testing.assert_frame_equal(test_events, original_snapshot)
    assert stats["raw_test_user_item_pairs"] == 2
    assert stats["excluded_seen_user_item_pairs"] == 1
    assert stats["eligible_unseen_user_item_pairs"] == 1

    # Recall@2, MAP@2, and NDCG@2 must be 1.0 (not reduced to 0.5 by I_SEEN)
    for strat in ("strat_a", "strat_b"):
        m = metrics["strategies"][strat]["overall"]["users_with_relevant_items"]
        assert m["recall_at_2"] == pytest.approx(1.0)
        assert m["map_at_2"] == pytest.approx(1.0)
        assert m["ndcg_at_2"] == pytest.approx(1.0)

    # All strategies see identical relevant_item_count per user
    counts = user_df.groupby("strategy")["relevant_item_count"].apply(list).to_dict()
    assert counts["strat_a"] == [1]
    assert counts["strat_b"] == [1]
