"""Unit tests for Phase 18 ranking, coverage, and diversity metrics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from recommender.evaluation.evaluation_metrics import (
    average_precision_at_k,
    compute_catalogue_and_diversity_metrics,
    evaluate_user_recommendations,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_user_metrics,
)


def test_precision_recall_map_and_ndcg_manual_verification() -> None:
    recs = ["I1", "I2", "I3", "I4", "I5"]
    rel_binary = {"I1", "I3", "I6"}
    rel_graded = {"I1": 3, "I3": 1, "I6": 2}

    # Hits at ranks 1 (I1) and 3 (I3) -> 2 hits out of 5
    assert precision_at_k(recs, rel_binary, 5) == pytest.approx(2 / 5)
    # 2 hits out of 3 relevant items
    assert recall_at_k(recs, rel_binary, 5) == pytest.approx(2 / 3)
    # AP@5 = (1/1 + 2/3) / min(3, 5) = (5/3) / 3 = 5/9
    assert average_precision_at_k(recs, rel_binary, 5) == pytest.approx(5 / 9)

    # DCG@5 = (2^3 - 1)/log2(2) + (2^1 - 1)/log2(4) = 7/1 + 1/2 = 7.5
    # IDCG@5 = (2^3 - 1)/log2(2) + (2^2 - 1)/log2(3) + (2^1 - 1)/log2(4)
    dcg = (2**3 - 1) / math.log2(2) + (2**1 - 1) / math.log2(4)
    idcg = (
        (2**3 - 1) / math.log2(2)
        + (2**2 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    )
    assert ndcg_at_k(recs, rel_graded, 5) == pytest.approx(dcg / idcg)


def test_zero_relevant_empty_short_duplicate_and_invalid_items() -> None:
    # Zero relevant items -> all metrics must be 0.0 (never inflate to 1.0)
    assert precision_at_k(["I1", "I2"], set(), 5) == 0.0
    assert recall_at_k(["I1", "I2"], set(), 5) == 0.0
    assert average_precision_at_k(["I1", "I2"], set(), 5) == 0.0
    assert ndcg_at_k(["I1", "I2"], {}, 5) == 0.0

    # Empty recommendations -> 0.0
    assert precision_at_k([], {"I1"}, 5) == 0.0
    assert recall_at_k([], {"I1"}, 5) == 0.0
    assert average_precision_at_k([], {"I1"}, 5) == 0.0
    assert ndcg_at_k([], {"I1": 3}, 5) == 0.0

    # Fewer recommendations than K -> Precision@K still divides by fixed K
    assert precision_at_k(["I1"], {"I1"}, 5) == pytest.approx(1 / 5)

    # Duplicate recommendations and invalid catalogue items are stripped cleanly
    noisy_recs = ["BAD_ITEM", "I1", "I1", "I2"]
    assert precision_at_k(noisy_recs, {"I1"}, 2, valid_item_ids={"I1", "I2"}) == pytest.approx(0.5)
    assert recall_at_k(noisy_recs, {"I1"}, 2, valid_item_ids={"I1", "I2"}) == pytest.approx(1.0)


def test_summary_denominators_and_coverage_diversity() -> None:
    items_df = pd.DataFrame(
        [
            {"item_id": "I1", "category": "Books"},
            {"item_id": "I2", "category": "Sports"},
            {"item_id": "I3", "category": "Books"},
            {"item_id": "I4", "category": "Electronics"},
        ]
    )
    recs_by_user = {
        "U1": ["I1", "I2"],  # warm, has relevant item I1
        "U2": ["I1", "I3"],  # cold-start, zero relevant items
    }
    user_df = evaluate_user_recommendations(
        eval_user_ids=["U1", "U2"],
        recommendations_by_user=recs_by_user,
        binary_truth_by_user={"U1": {"I1"}},
        graded_truth_by_user={"U1": {"I1": 3}},
        ks=(2,),
        valid_item_ids={"I1", "I2", "I3", "I4"},
        warm_user_ids={"U1"},
    )
    summary = summarize_user_metrics(user_df, ks=(2,))

    assert summary["all_evaluated_users"]["users_evaluated"] == 2
    assert summary["all_evaluated_users"]["users_with_relevant_items"] == 1
    assert summary["all_evaluated_users"]["users_without_relevant_items"] == 1
    assert summary["all_evaluated_users"]["ndcg_at_2"] == pytest.approx(0.5)

    assert summary["users_with_relevant_items"]["users_evaluated"] == 1
    assert summary["users_with_relevant_items"]["ndcg_at_2"] == pytest.approx(1.0)

    cov = compute_catalogue_and_diversity_metrics(["U1", "U2"], recs_by_user, items_df, k=2)
    assert cov["distinct_recommended_items"] == 3  # I1, I2, I3 out of 4
    assert cov["catalogue_coverage"] == pytest.approx(3 / 4)
    # U1 has 2 categories / 2 items = 1.0; U2 has 1 category / 2 items = 0.5 -> avg 0.75
    assert cov["avg_category_diversity"] == pytest.approx(0.75)
