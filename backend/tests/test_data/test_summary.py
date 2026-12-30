"""Unit tests for dataset summary calculations."""

from __future__ import annotations

import pandas as pd

from recommender.data.summary import format_summary, summarize_datasets


def test_summarize_datasets_exact_counts() -> None:
    """Summary calculations should match exact hand-built DataFrame statistics."""
    users = pd.DataFrame(
        {
            "user_id": ["U0001", "U0002", "U0003"],
            "age_group": ["25-34", "18-24", "35-44"],
            "location": ["Mumbai", "Delhi", "Pune"],
            "registration_date": ["2024-10-01", "2024-11-01", "2024-12-01"],
        }
    )
    items = pd.DataFrame(
        {
            "item_id": ["I0001", "I0002", "I0003"],
            "title": ["Headphones", "Sneakers", "Yoga Mat"],
            "category": ["Electronics", "Fashion", "Electronics"],
            "brand": ["Voltix", "Veloce", "NovaTech"],
            "price": [99.99, 59.50, 45.00],
            "desc_text": ["Desc 1", "Desc 2", "Desc 3"],
            "tags": ["audio", "shoes", "tech"],
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["U0001", "U0001", "U0002", "U0002"],
            "item_id": ["I0001", "I0001", "I0002", "I0001"],
            "event": ["view", "cart", "view", "purchase"],
            "ts": [
                "2025-01-01T10:00:00Z",
                "2025-01-01T10:05:00Z",
                "2025-01-02T12:00:00Z",
                "2025-01-03T15:30:00Z",
            ],
        }
    )

    summary = summarize_datasets(users, items, events)

    assert summary["total_users"] == 3
    assert summary["total_products"] == 3
    assert summary["total_events"] == 4
    assert summary["unique_event_types"] == 3
    assert summary["products_per_category"] == {"Electronics": 2, "Fashion": 1}
    assert summary["interactions_per_event_type"] == {
        "cart": 1,
        "purchase": 1,
        "view": 2,
    }
    assert summary["date_range"] == {
        "start": "2025-01-01T10:00:00Z",
        "end": "2025-01-03T15:30:00Z",
    }
    assert summary["unique_users_in_events"] == 2
    assert summary["unique_products_in_events"] == 2

    formatted = format_summary(summary)
    assert "Total users:" in formatted
    assert "Electronics: 2" in formatted
