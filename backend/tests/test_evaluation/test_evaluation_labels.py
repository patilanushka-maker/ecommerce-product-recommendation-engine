"""Unit tests for Phase 18 test-period relevance label generation."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.evaluation.evaluation_labels import (
    build_test_relevance_labels,
    build_user_ground_truth_maps,
)


def test_binary_graded_and_repeated_event_aggregation() -> None:
    test_events = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "I1", "event": "view", "ts": "2025-03-19T10:00:00Z"},
            {"user_id": "U1", "item_id": "I1", "event": "cart", "ts": "2025-03-19T10:05:00Z"},
            {"user_id": "U1", "item_id": "I1", "event": "purchase", "ts": "2025-03-19T10:10:00Z"},
            {"user_id": "U1", "item_id": "I2", "event": "view", "ts": "2025-03-20T12:00:00Z"},
            {"user_id": "U1", "item_id": "I2", "event": "cart", "ts": "2025-03-20T12:05:00Z"},
            {"user_id": "U2", "item_id": "I3", "event": "view", "ts": "2025-03-21T08:00:00Z"},
        ]
    )

    labels = build_test_relevance_labels(
        test_events,
        valid_item_ids={"I1", "I2", "I3"},
        historical_cutoff_ts="2025-03-04T10:31:57Z",
    )

    assert len(labels) == 3
    by_pair = {
        (row.user_id, row.item_id): row for row in labels.itertuples(index=False)
    }

    assert by_pair[("U1", "I1")].binary_relevance == 1
    assert by_pair[("U1", "I1")].graded_relevance == 3
    assert by_pair[("U1", "I1")].event_count == 3
    assert by_pair[("U1", "I1")].total_event_weight == pytest.approx(9.0)  # 1 + 3 + 5

    assert by_pair[("U1", "I2")].binary_relevance == 1
    assert by_pair[("U1", "I2")].graded_relevance == 2
    assert by_pair[("U1", "I2")].event_count == 2
    assert by_pair[("U1", "I2")].total_event_weight == pytest.approx(4.0)  # 1 + 3

    assert by_pair[("U2", "I3")].graded_relevance == 1

    binary_map, graded_map = build_user_ground_truth_maps(labels)
    assert binary_map == {"U1": {"I1", "I2"}, "U2": {"I3"}}
    assert graded_map == {"U1": {"I1": 3, "I2": 2}, "U2": {"I3": 1}}


def test_invalid_catalogue_items_excluded_and_cutoff_enforced() -> None:
    events = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "I1", "event": "view", "ts": "2025-03-19T10:00:00Z"},
            {"user_id": "U1", "item_id": "I_UNKNOWN", "event": "purchase", "ts": "2025-03-19T11:00:00Z"},
        ]
    )
    filtered = build_test_relevance_labels(events, valid_item_ids={"I1"})
    assert filtered["item_id"].tolist() == ["I1"]

    leaky_events = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "I1", "event": "view", "ts": "2025-03-04T10:31:57Z"},
        ]
    )
    with pytest.raises(ValueError, match="Temporal leakage"):
        build_test_relevance_labels(
            leaky_events,
            historical_cutoff_ts="2025-03-04T10:31:57Z",
        )


def test_seen_training_pairs_excluded_while_unseen_pairs_preserved_and_input_unchanged() -> None:
    test_events = pd.DataFrame(
        [
            # Seen in training -> must be excluded from eligible unseen-item ground truth
            {"user_id": "U1", "item_id": "I_SEEN", "event": "purchase", "ts": "2025-03-19T10:00:00Z"},
            # Unseen in training with repeated test events -> single label with strongest grade (3)
            {"user_id": "U1", "item_id": "I_UNSEEN", "event": "view", "ts": "2025-03-19T11:00:00Z"},
            {"user_id": "U1", "item_id": "I_UNSEEN", "event": "purchase", "ts": "2025-03-19T11:05:00Z"},
        ]
    )
    original_snapshot = test_events.copy(deep=True)

    labels = build_test_relevance_labels(
        test_events,
        valid_item_ids={"I_SEEN", "I_UNSEEN"},
        historical_cutoff_ts="2025-03-04T10:31:57Z",
        seen_user_item_pairs={("U1", "I_SEEN")},
    )

    # Original test events DataFrame is never modified
    pd.testing.assert_frame_equal(test_events, original_snapshot)

    assert len(labels) == 1
    assert labels.iloc[0]["user_id"] == "U1"
    assert labels.iloc[0]["item_id"] == "I_UNSEEN"
    assert int(labels.iloc[0]["binary_relevance"]) == 1
    assert int(labels.iloc[0]["graded_relevance"]) == 3
    assert int(labels.iloc[0]["event_count"]) == 2
