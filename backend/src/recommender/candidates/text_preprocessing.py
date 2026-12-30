"""Beginner-friendly text preprocessing utilities for product catalog TF-IDF.

Combines product title, category, brand, description, and tags into a single
clean lowercase text string per product while preserving useful tokens (such as
brand names, model numbers, and product attributes).

Never mutates the original catalog DataFrame.
"""

from __future__ import annotations

import pandas as pd

PRODUCT_TEXT_FIELDS: tuple[str, ...] = (
    "title",
    "category",
    "brand",
    "desc_text",
    "tags",
)


def normalize_text(value: object) -> str:
    """Safely convert a field value to lowercase text with collapsed whitespace.

    Missing values (``None``, ``NaN``) return an empty string ``""``.
    """
    if value is None or pd.isna(value):
        return ""
    text = str(value).lower()
    # Collapse tabs, newlines, and repeated spaces into single spaces
    return " ".join(text.split())


def build_product_text(
    items_df: pd.DataFrame,
    fields: tuple[str, ...] = PRODUCT_TEXT_FIELDS,
) -> pd.Series:
    """Combine product metadata columns into one normalized text string per product.

    Args:
        items_df: Product catalog DataFrame (left unchanged).
        fields: Ordered tuple of text columns to combine. Missing optional
            columns are skipped safely.

    Returns:
        ``pd.Series`` of combined lowercase strings aligned with ``items_df.index``.
    """
    if items_df.empty:
        return pd.Series(dtype="string", index=items_df.index)

    present_fields = [col for col in fields if col in items_df.columns]
    if not present_fields:
        return pd.Series([""] * len(items_df), index=items_df.index, dtype="string")

    combined_texts: list[str] = []
    for row in items_df[present_fields].itertuples(index=False, name=None):
        parts = [normalize_text(val) for val in row]
        non_empty = [part for part in parts if part]
        combined_texts.append(" ".join(non_empty))

    return pd.Series(combined_texts, index=items_df.index, dtype="string")
