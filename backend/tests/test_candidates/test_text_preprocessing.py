"""Unit tests for product text preprocessing."""

from __future__ import annotations

import pandas as pd

from recommender.candidates.text_preprocessing import build_product_text, normalize_text


def test_normalize_text_lowercase_whitespace_and_missing() -> None:
    """normalize_text should lowercase, collapse whitespace, and safely handle None/NaN."""
    assert normalize_text("  Pro   USB-C\tHub \n 2  ") == "pro usb-c hub 2"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_build_product_text_combines_fields_without_mutating_catalog() -> None:
    """build_product_text should combine fields cleanly while leaving items_df unchanged."""
    items = pd.DataFrame(
        {
            "item_id": ["I1", "I2"],
            "title": ["Wireless Headphones", "Yoga Mat"],
            "category": ["Electronics", "Sports"],
            "brand": ["Voltix", "ApexFit"],
            "desc_text": ["Great   audio  ", None],
            "tags": ["audio wireless", "fitness"],
        }
    )
    items_copy = items.copy()

    texts = build_product_text(items)

    pd.testing.assert_frame_equal(items, items_copy)
    assert texts.iloc[0] == "wireless headphones electronics voltix great audio audio wireless"
    assert texts.iloc[1] == "yoga mat sports apexfit fitness"
