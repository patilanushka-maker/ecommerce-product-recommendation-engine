"""Pydantic schemas for product catalogue endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ProductItem(BaseModel):
    """Single product catalogue record using actual catalogue columns."""

    item_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    category: str | None = None
    brand: str | None = None
    price: float = Field(..., gt=0.0)
    desc_text: str | None = None
    tags: str | None = None


class ProductListResponse(BaseModel):
    """Paginated product catalogue response."""

    total: int = Field(..., ge=0)
    skip: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    items: list[ProductItem]
