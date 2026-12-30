"""Unit tests for graded relevance label assignment."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.ranking.labels import assign_relevance_labels


def test_assign_relevance_labels_strongest_event_and_zero_default() -> None:
    """Strongest future event (purchase=3 > cart=2 > view=1) wins; no interaction -> 0."""
    candidates = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U1"],
            "item_id": ["I1", "I2", "I3", "I4"],
        }
    )
    future_events = pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U1", "U1", "U1", "U2"],
            "item_id": ["I1", "I1", "I2", "I2", "I3", "I99"],
            # I1: view + purchase -> 3
            # I2: view + cart     -> 2
            # I3: view            -> 1
            # I4: none            -> 0
            # (U2, I99) is not a candidate -> must NOT appear in output
            "event": ["view", "purchase", "view", "cart", "view", "purchase"],
        }
    )

    labeled = assign_relevance_labels(candidates, future_events)
    assert len(labeled) == 4
    assert labeled["item_id"].tolist() == ["I1", "I2", "I3", "I4"]
    assert labeled["relevance_label"].tolist() == [3, 2, 1, 0]


def test_assign_relevance_labels_empty_future_and_invalid_event() -> None:
    """Empty future events assign 0; unsupported event types raise ValueError."""
    candidates = pd.DataFrame({"user_id": ["U1"], "item_id": ["I1"]})
    empty_future = pd.DataFrame(columns=["user_id", "item_id", "event"])
    labeled = assign_relevance_labels(candidates, empty_future)
    assert labeled["relevance_label"].tolist() == [0]

    bad_future = pd.DataFrame({"user_id": ["U1"], "item_id": ["I1"], "event": ["bookmark"]})
    with pytest.raises(ValueError, match="Unsupported event types"):
        assign_relevance_labels(candidates, bad_future)
