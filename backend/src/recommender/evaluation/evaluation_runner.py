"""Leakage-safe offline evaluation runner for the E-Commerce Recommendation Engine.

Strict separation of concerns:
    Stage 1 (Historical Recommendation Inputs):
        Loads ONLY training-period interactions (``train_events.parquet``),
        catalogue/user metadata, training-derived retrieval artifacts, and the
        existing trained LightGBM model. Test events are NEVER passed to any
        candidate generator, feature builder, popularity calculator, or ranker.
    Stage 2 (Independent Test Ground Truth):
        Loads ``test_events.parquet`` separately, verifies every test timestamp
        is strictly after the historical cutoff, and builds deduplicated binary
        and graded relevance labels.
    Stage 3 (Metrics & Reporting):
        Evaluates all strategies identically across K = 5 and K = 10, reporting
        all-user and positive-bearing-user cohorts, warm/cold-start segments,
        and catalogue coverage / category diversity.

CLI usage:
    python -m recommender.evaluation.evaluation_runner
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from recommender.candidates.hybrid_candidate_generator import generate_hybrid_candidates
from recommender.candidates.popularity_candidate_generator import (
    generate_popularity_candidates,
)
from recommender.config.constants import DEFAULT_EVENT_WEIGHTS
from recommender.config.settings import Settings, get_settings
from recommender.data.loader import load_users
from recommender.evaluation.evaluation_labels import (
    build_test_relevance_labels,
    build_user_ground_truth_maps,
)
from recommender.evaluation.evaluation_metrics import (
    compute_catalogue_and_diversity_metrics,
    evaluate_user_recommendations,
    summarize_user_metrics,
)
from recommender.evaluation.evaluation_report import (
    compute_file_sha256,
    save_evaluation_artifacts,
)
from recommender.postprocessing import postprocess_recommendations
from recommender.ranking.labels import EVENT_TO_RELEVANCE
from recommender.services.recommendation_service import RecommendationService

DEFAULT_EVAL_KS: tuple[int, ...] = (5, 10)
STRATEGY_POPULARITY = "popularity_baseline"
STRATEGY_HYBRID = "hybrid_candidates"
STRATEGY_LIGHTGBM = "lightgbm_ranked"


def generate_popularity_baseline_recommendations(
    user_id: str,
    service: RecommendationService,
    *,
    top_n: int = 10,
    max_per_category: int | None = 3,
    candidate_pool_size: int = 30,
) -> list[str]:
    """Generate popularity-baseline recommendations using historical training data only.

    Applies the same seen-item exclusion, catalogue filtering, and category
    diversity constraints as the final recommender for a fair comparison.
    """
    if service.popularity_df is None or service.popularity_df.empty:
        return []

    pop_candidates = generate_popularity_candidates(
        user_id,
        service.popularity_df,
        train_interactions_df=service.history_interactions_df,
        max_candidates=max(candidate_pool_size, top_n),
    )
    if pop_candidates.empty:
        return []

    scored = pop_candidates.rename(columns={"candidate_score": "ranking_score"}).copy()
    scored["recommendation_sources"] = scored["recommendation_source"].apply(lambda s: [str(s)])

    final_df = postprocess_recommendations(
        user_id,
        scored,
        service.items_df,
        train_interactions_df=service.history_interactions_df,
        popularity_df=service.popularity_df,
        top_n=top_n,
        max_per_category=max_per_category,
        score_column="ranking_score",
    )
    return final_df["item_id"].astype(str).tolist()


def generate_hybrid_baseline_recommendations(
    user_id: str,
    service: RecommendationService,
    *,
    top_n: int = 10,
    max_per_category: int | None = 3,
    candidate_pool_size: int = 20,
    per_source_limit: int = 30,
) -> list[str]:
    """Generate pre-LightGBM hybrid candidate recommendations ordered by ``hybrid_score``.

    Uses the exact same Phase 10 hybrid candidates and Phase 13 post-processing
    constraints as ``RecommendationService``, omitting only the LightGBM ranker.
    """
    hybrid_df = generate_hybrid_candidates(
        user_id,
        train_interactions_df=service.history_interactions_df,
        cooccurrence_df=service.cooccurrence_df,
        content_similarity_df=service.content_similarity_df,
        faiss_bundle=service.faiss_bundle,
        popularity_df=service.popularity_df,
        weights=service.weights,
        max_candidates=max(candidate_pool_size, top_n),
        per_source_limit=per_source_limit,
    )
    if hybrid_df.empty:
        return []

    scored = hybrid_df.rename(columns={"hybrid_score": "ranking_score"}).copy()
    final_df = postprocess_recommendations(
        user_id,
        scored,
        service.items_df,
        train_interactions_df=service.history_interactions_df,
        popularity_df=service.popularity_df,
        top_n=top_n,
        max_per_category=max_per_category,
        score_column="ranking_score",
    )
    return final_df["item_id"].astype(str).tolist()


def generate_lightgbm_recommendations(
    user_id: str,
    service: RecommendationService,
    *,
    top_n: int = 10,
    max_per_category: int | None = 3,
    candidate_pool_size: int = 20,
    per_source_limit: int = 30,
) -> list[str]:
    """Generate final LightGBM-ranked, post-processed recommendations via ``RecommendationService``."""
    response = service.recommend_with_details(
        user_id,
        top_n=top_n,
        max_per_category=max_per_category,
        candidate_pool_size=candidate_pool_size,
        per_source_limit=per_source_limit,
    )
    return response.recommendations["item_id"].astype(str).tolist()


def evaluate_strategies(
    *,
    eval_user_ids: Sequence[str],
    warm_user_ids: Sequence[str],
    items_df: pd.DataFrame,
    test_events_df: pd.DataFrame,
    historical_cutoff_ts: str | pd.Timestamp,
    strategy_generators: Mapping[str, Callable[[str], list[str]]],
    seen_user_item_pairs: Sequence[tuple[str, str]] | set[tuple[str, str]] | None = None,
    ks: Sequence[int] = DEFAULT_EVAL_KS,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Run leakage-safe unseen-item evaluation across one or more recommendation strategies.

    Note: ``strategy_generators`` are invoked ONLY with ``user_id``; they never
    receive ``test_events_df`` or any test-period labels. When
    ``seen_user_item_pairs`` is supplied, previously seen historical pairs are
    excluded from the eligible ground-truth denominator without modifying
    ``test_events_df``.
    """
    valid_item_ids = set(items_df["item_id"].astype(str))
    sorted_eval_users = sorted({str(u) for u in eval_user_ids})
    warm_set = {str(u) for u in warm_user_ids}

    # Stage 1: Generate all recommendations BEFORE reading or applying test labels
    recs_by_strategy: dict[str, dict[str, list[str]]] = {}
    for strategy_name, generator_fn in strategy_generators.items():
        recs_by_strategy[strategy_name] = {
            uid: list(generator_fn(uid)) for uid in sorted_eval_users
        }

    # Stage 2: Independently build test-period ground truth with cutoff & unseen-item enforcement
    raw_labels_df = build_test_relevance_labels(
        test_events_df,
        valid_item_ids=valid_item_ids,
        historical_cutoff_ts=historical_cutoff_ts,
        seen_user_item_pairs=None,
    )
    labels_df = build_test_relevance_labels(
        test_events_df,
        valid_item_ids=valid_item_ids,
        historical_cutoff_ts=historical_cutoff_ts,
        seen_user_item_pairs=seen_user_item_pairs,
    )
    binary_truth, graded_truth = build_user_ground_truth_maps(labels_df)

    # Stage 3: Compute overall, segment, and coverage/diversity metrics
    strategy_reports: dict[str, Any] = {}
    all_user_frames: list[pd.DataFrame] = []

    for strategy_name, recs_by_user in recs_by_strategy.items():
        user_df = evaluate_user_recommendations(
            sorted_eval_users,
            recs_by_user,
            binary_truth,
            graded_truth,
            ks=ks,
            valid_item_ids=valid_item_ids,
            warm_user_ids=warm_set,
        )
        user_df.insert(0, "strategy", strategy_name)
        all_user_frames.append(user_df)

        overall = summarize_user_metrics(user_df, ks=ks)
        segments: dict[str, Any] = {}
        for seg_name in ("warm", "cold_start"):
            seg_df = user_df.loc[user_df["segment"] == seg_name]
            segments[seg_name] = summarize_user_metrics(seg_df, ks=ks)

        coverage_by_k = {
            f"k_{k}": compute_catalogue_and_diversity_metrics(
                sorted_eval_users,
                recs_by_user,
                items_df,
                k,
            )
            for k in ks
        }

        strategy_reports[strategy_name] = {
            "overall": overall,
            "segments": segments,
            "coverage_and_diversity": coverage_by_k,
        }

    combined_user_df = (
        pd.concat(all_user_frames, ignore_index=True) if all_user_frames else pd.DataFrame()
    )

    raw_pair_count = int(len(raw_labels_df))
    eligible_pair_count = int(len(labels_df))
    excluded_seen_pair_count = raw_pair_count - eligible_pair_count

    test_stats = {
        "test_event_count": int(len(test_events_df)),
        "raw_test_user_item_pairs": raw_pair_count,
        "excluded_seen_user_item_pairs": excluded_seen_pair_count,
        "eligible_unseen_user_item_pairs": eligible_pair_count,
        "distinct_test_users": int(len(binary_truth)),
        "distinct_test_items": int(labels_df["item_id"].nunique()) if not labels_df.empty else 0,
        "test_start_ts": str(test_events_df["ts"].min()) if not test_events_df.empty else None,
        "test_end_ts": str(test_events_df["ts"].max()) if not test_events_df.empty else None,
        "evaluated_users_total": len(sorted_eval_users),
        "evaluated_users_warm": sum(1 for u in sorted_eval_users if u in warm_set),
        "evaluated_users_cold_start": sum(1 for u in sorted_eval_users if u not in warm_set),
        "evaluated_users_with_relevant_items": sum(1 for u in sorted_eval_users if u in binary_truth),
        "evaluated_users_without_relevant_items": sum(
            1 for u in sorted_eval_users if u not in binary_truth
        ),
    }

    metrics_payload: dict[str, Any] = {
        "ks": list(ks),
        "strategies": strategy_reports,
    }
    return metrics_payload, combined_user_df, test_stats


def run_offline_evaluation(
    settings: Settings | None = None,
    *,
    output_dir: Path | None = None,
    top_n: int = 10,
    max_per_category: int | None = 3,
    ks: Sequence[int] = DEFAULT_EVAL_KS,
) -> dict[str, Any]:
    """Execute the full Phase 18 offline evaluation and persist all artifacts."""
    cfg = settings or get_settings()
    eval_output_dir = output_dir or cfg.evaluation_dir

    # Load historical service (strictly training-period history & pre-trained artifacts)
    service = RecommendationService.from_artifacts(cfg)
    users_df = load_users(cfg.raw_users_path)
    eval_user_ids = sorted(users_df["user_id"].astype(str).unique().tolist())

    historical_cutoff_ts = str(service.history_events_df["ts"].max())
    historical_start_ts = str(service.history_events_df["ts"].min())
    warm_user_ids = sorted(service.history_events_df["user_id"].astype(str).unique().tolist())
    seen_user_item_pairs = set(
        zip(
            service.history_events_df["user_id"].astype(str),
            service.history_events_df["item_id"].astype(str),
        )
    )

    # Load untouched test-period events ONLY for ground-truth label generation
    test_events_path = cfg.data_processed_dir / "test_events.parquet"
    if not test_events_path.exists():
        raise FileNotFoundError(f"Test events file not found: '{test_events_path}'.")
    test_events_df = pd.read_parquet(test_events_path)

    effective_top_n = max(top_n, max(ks))
    strategy_generators: dict[str, Callable[[str], list[str]]] = {
        STRATEGY_POPULARITY: lambda uid: generate_popularity_baseline_recommendations(
            uid,
            service,
            top_n=effective_top_n,
            max_per_category=max_per_category,
        ),
        STRATEGY_HYBRID: lambda uid: generate_hybrid_baseline_recommendations(
            uid,
            service,
            top_n=effective_top_n,
            max_per_category=max_per_category,
        ),
        STRATEGY_LIGHTGBM: lambda uid: generate_lightgbm_recommendations(
            uid,
            service,
            top_n=effective_top_n,
            max_per_category=max_per_category,
        ),
    }

    metrics_payload, user_results_df, test_stats = evaluate_strategies(
        eval_user_ids=eval_user_ids,
        warm_user_ids=warm_user_ids,
        items_df=service.items_df,
        test_events_df=test_events_df,
        historical_cutoff_ts=historical_cutoff_ts,
        strategy_generators=strategy_generators,
        seen_user_item_pairs=seen_user_item_pairs,
        ks=ks,
    )

    artifact_hashes = {
        "lambdamart_model.txt": compute_file_sha256(cfg.ranker_model_path),
        "train_events.parquet": compute_file_sha256(cfg.data_processed_dir / "train_events.parquet"),
        "validation_events.parquet": compute_file_sha256(
            cfg.data_processed_dir / "validation_events.parquet"
        ),
        "test_events.parquet": compute_file_sha256(test_events_path),
        "items.csv": compute_file_sha256(cfg.raw_items_path),
        "users.csv": compute_file_sha256(cfg.raw_users_path),
        "product_popularity.parquet": compute_file_sha256(
            cfg.features_dir / "product_popularity.parquet"
        ),
        "product_faiss.index": compute_file_sha256(cfg.indexes_dir / "product_faiss.index"),
    }

    metadata_payload: dict[str, Any] = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_period": {
            "source": "data/processed/train_events.parquet",
            "start_ts": historical_start_ts,
            "cutoff_ts": historical_cutoff_ts,
            "event_count": int(len(service.history_events_df)),
        },
        "test_period": {
            "source": "data/processed/test_events.parquet",
            "start_ts": test_stats["test_start_ts"],
            "end_ts": test_stats["test_end_ts"],
            "event_count": test_stats["test_event_count"],
            "raw_user_item_pairs": test_stats["raw_test_user_item_pairs"],
            "excluded_seen_user_item_pairs": test_stats["excluded_seen_user_item_pairs"],
            "eligible_unseen_user_item_pairs": test_stats["eligible_unseen_user_item_pairs"],
            "distinct_eligible_test_users": test_stats["distinct_test_users"],
            "distinct_eligible_test_items": test_stats["distinct_test_items"],
        },
        "user_counts": {
            "evaluated_users_total": test_stats["evaluated_users_total"],
            "evaluated_users_warm": test_stats["evaluated_users_warm"],
            "evaluated_users_cold_start": test_stats["evaluated_users_cold_start"],
            "users_with_relevant_items": test_stats["evaluated_users_with_relevant_items"],
            "users_without_relevant_items": test_stats["evaluated_users_without_relevant_items"],
        },
        "evaluation_config": {
            "evaluation_task": "unseen_item_recommendation",
            "seen_item_policy": (
                "User-item pairs present in historical train_events.parquet before the "
                "cutoff are excluded from eligible ground-truth relevance labels to match "
                "the serving pipeline's seen-item exclusion policy. Original "
                "test_events.parquet is never modified."
            ),
            "ks": list(ks),
            "top_n": effective_top_n,
            "max_per_category": max_per_category,
            "strategies": list(strategy_generators.keys()),
            "random_seed": cfg.random_seed,
        },
        "relevance_definitions": {
            "implicit_feedback_weights": dict(DEFAULT_EVENT_WEIGHTS),
            "graded_relevance_scale": {"no_interaction": 0, **EVENT_TO_RELEVANCE},
            "binary_relevance_rule": "1 if user had >= 1 test interaction with item, else 0",
            "repeated_event_rule": "Collapsed per (user_id, item_id) using strongest observed test event",
        },
        "metric_definitions": {
            "version": "1.0",
            "precision_at_k": "|Rec_K ∩ Rel| / K (fixed denominator K)",
            "recall_at_k": "|Rec_K ∩ Rel| / |Rel| if |Rel| > 0 else 0.0",
            "map_at_k": "Mean of AP@K (binary relevance, denominator min(|Rel|, K), 0.0 if |Rel| == 0)",
            "ndcg_at_k": "Graded DCG@K / IDCG@K using (2^rel - 1) / log2(rank + 1), 0.0 if IDCG@K == 0",
            "zero_relevant_user_convention": (
                "Users with 0 relevant test items receive 0.0 (never 1.0). "
                "Both all_evaluated_users and users_with_relevant_items are reported."
            ),
        },
        "model_and_artifact_sha256": artifact_hashes,
    }

    saved_paths = save_evaluation_artifacts(
        eval_output_dir,
        metrics_payload=metrics_payload,
        metadata_payload=metadata_payload,
        user_results_df=user_results_df,
    )

    return {
        "metrics": metrics_payload,
        "metadata": metadata_payload,
        "saved_paths": {k: str(v) for k, v in saved_paths.items()},
    }


def _print_report(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== Phase 18 Offline Recommendation Evaluation ===")
    print(
        f"Historical cutoff: {meta['historical_period']['cutoff_ts']} "
        f"({meta['historical_period']['event_count']} train events)"
    )
    print(
        f"Test period:       {meta['test_period']['start_ts']} -> "
        f"{meta['test_period']['end_ts']} ({meta['test_period']['event_count']} test events)"
    )
    uc = meta["user_counts"]
    print(
        f"Evaluated users:   {uc['evaluated_users_total']} total "
        f"({uc['evaluated_users_warm']} warm, {uc['evaluated_users_cold_start']} cold-start) | "
        f"{uc['users_with_relevant_items']} with relevant items, "
        f"{uc['users_without_relevant_items']} without"
    )
    for strategy_name, sdata in result["metrics"]["strategies"].items():
        print(f"\nStrategy: {strategy_name}")
        for cohort in ("all_evaluated_users", "users_with_relevant_items"):
            m = sdata["overall"][cohort]
            print(
                f"  [{cohort} (n={m['users_evaluated']})] "
                f"P@5={m['precision_at_5']:.4f} R@5={m['recall_at_5']:.4f} "
                f"MAP@5={m['map_at_5']:.4f} NDCG@5={m['ndcg_at_5']:.4f} | "
                f"P@10={m['precision_at_10']:.4f} R@10={m['recall_at_10']:.4f} "
                f"MAP@10={m['map_at_10']:.4f} NDCG@10={m['ndcg_at_10']:.4f}"
            )
        cov10 = sdata["coverage_and_diversity"]["k_10"]
        print(
            f"  [coverage@10] items={cov10['distinct_recommended_items']}/{cov10['catalogue_size']} "
            f"({cov10['catalogue_coverage']:.4f}), "
            f"avg_cats={cov10['avg_represented_categories']:.2f}, "
            f"avg_cat_diversity={cov10['avg_category_diversity']:.4f}"
        )


if __name__ == "__main__":
    eval_result = run_offline_evaluation()
    _print_report(eval_result)
