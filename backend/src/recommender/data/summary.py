"""Simple, readable dataset summary utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd


def summarize_datasets(
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute beginner-friendly summary statistics across users, items, and events."""
    parsed_ts = pd.to_datetime(events_df["ts"], errors="coerce", utc=True).dropna()
    date_start = parsed_ts.min().strftime("%Y-%m-%dT%H:%M:%SZ") if not parsed_ts.empty else None
    date_end = parsed_ts.max().strftime("%Y-%m-%dT%H:%M:%SZ") if not parsed_ts.empty else None

    products_per_category = {
        str(cat): int(count)
        for cat, count in items_df["category"].value_counts().sort_index().items()
    }
    interactions_per_event_type = {
        str(evt): int(count)
        for evt, count in events_df["event"].value_counts().sort_index().items()
    }

    return {
        "total_users": int(len(users_df)),
        "total_products": int(len(items_df)),
        "total_events": int(len(events_df)),
        "unique_event_types": int(events_df["event"].nunique(dropna=True)),
        "products_per_category": products_per_category,
        "interactions_per_event_type": interactions_per_event_type,
        "date_range": {
            "start": date_start,
            "end": date_end,
        },
        "unique_users_in_events": int(events_df["user_id"].nunique(dropna=True)),
        "unique_products_in_events": int(events_df["item_id"].nunique(dropna=True)),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Format a dataset summary dictionary as human-readable text."""
    lines = [
        "=== Dataset Summary ===",
        f"Total users:               {summary['total_users']}",
        f"Total products:            {summary['total_products']}",
        f"Total interaction events:  {summary['total_events']}",
        f"Unique event types:        {summary['unique_event_types']}",
        f"Unique users in events:    {summary['unique_users_in_events']}",
        f"Unique products in events: {summary['unique_products_in_events']}",
        f"Interaction date range:    {summary['date_range']['start']} -> {summary['date_range']['end']}",
        "Products per category:",
    ]
    for category, count in summary["products_per_category"].items():
        lines.append(f"  - {category}: {count}")
    lines.append("Interactions per event type:")
    for event_type, count in summary["interactions_per_event_type"].items():
        lines.append(f"  - {event_type}: {count}")
    return "\n".join(lines)
