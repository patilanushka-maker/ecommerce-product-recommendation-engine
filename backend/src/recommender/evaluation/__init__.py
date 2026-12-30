"""Offline recommendation evaluation package (Phase 18)."""

from recommender.evaluation.evaluation_labels import (
    EVALUATION_LABEL_COLUMNS,
    build_test_relevance_labels,
    build_user_ground_truth_maps,
)
from recommender.evaluation.evaluation_metrics import (
    average_precision_at_k,
    compute_catalogue_and_diversity_metrics,
    evaluate_user_recommendations,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    sanitize_recommended_items,
    summarize_user_metrics,
)
from recommender.evaluation.evaluation_report import (
    compute_file_sha256,
    save_evaluation_artifacts,
)
from recommender.evaluation.evaluation_runner import (
    DEFAULT_EVAL_KS,
    STRATEGY_HYBRID,
    STRATEGY_LIGHTGBM,
    STRATEGY_POPULARITY,
    evaluate_strategies,
    run_offline_evaluation,
)

__all__ = [
    "DEFAULT_EVAL_KS",
    "EVALUATION_LABEL_COLUMNS",
    "STRATEGY_HYBRID",
    "STRATEGY_LIGHTGBM",
    "STRATEGY_POPULARITY",
    "average_precision_at_k",
    "build_test_relevance_labels",
    "build_user_ground_truth_maps",
    "compute_catalogue_and_diversity_metrics",
    "compute_file_sha256",
    "evaluate_strategies",
    "evaluate_user_recommendations",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "run_offline_evaluation",
    "sanitize_recommended_items",
    "save_evaluation_artifacts",
    "summarize_user_metrics",
]
