"""Product catalogue endpoints (paginated listing and individual item lookup)."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.dependencies import get_recommendation_service
from api.schemas.product import ProductItem, ProductListResponse
from recommender.services import RecommendationService

router = APIRouter(tags=["Products"])


def _safe_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _row_to_product(row: object) -> ProductItem:
    return ProductItem(
        item_id=str(getattr(row, "item_id")),
        title=str(getattr(row, "title")),
        category=_safe_str(getattr(row, "category", None)),
        brand=_safe_str(getattr(row, "brand", None)),
        price=float(getattr(row, "price")),
        desc_text=_safe_str(getattr(row, "desc_text", None)),
        tags=_safe_str(getattr(row, "tags", None)),
    )


@router.get("/items", response_model=ProductListResponse, summary="List catalogue products")
def list_items(
    skip: int = Query(default=0, ge=0, description="Number of products to skip"),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum products to return"),
    service: RecommendationService = Depends(get_recommendation_service),
) -> ProductListResponse:
    """Return a paginated slice of the product catalogue."""
    catalog = service.items_df
    total = int(len(catalog))
    page = catalog.iloc[skip : skip + limit]
    items = [_row_to_product(row) for row in page.itertuples(index=False)]
    return ProductListResponse(total=total, skip=skip, limit=limit, items=items)


@router.get("/items/{item_id}", response_model=ProductItem, summary="Get a single product by ID")
def get_item(
    item_id: str,
    service: RecommendationService = Depends(get_recommendation_service),
) -> ProductItem:
    """Return details for a single catalogue product, or 404 if not found."""
    cleaned_id = item_id.strip()
    matches = service.items_df.loc[service.items_df["item_id"].astype(str) == cleaned_id]
    if matches.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product '{cleaned_id}' not found.",
        )
    return _row_to_product(next(matches.itertuples(index=False)))
