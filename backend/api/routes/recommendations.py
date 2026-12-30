"""Recommendation serving route delegating directly to RecommendationService."""

from __future__ import annotations

import math

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.dependencies import get_recommendation_service
from api.schemas.recommendation import RecommendationAPIResponse, RecommendationItem
from recommender.services import RecommendationService

router = APIRouter(tags=["Recommendations"])


def _safe_float(value: object) -> float | None:
    """Convert NaN / Infinity / None safely to None (JSON null) without altering valid floats."""
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def _safe_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _parse_sources(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


@router.get(
    "/recommend/{user_id}",
    response_model=RecommendationAPIResponse,
    summary="Generate personalized product recommendations for a user",
)
def get_recommendations(
    user_id: str,
    top_n: int = Query(default=10, ge=1, le=100, description="Number of recommendations to return"),
    max_per_category: int | None = Query(
        default=3,
        ge=1,
        le=50,
        description="Maximum recommendations allowed per product category",
    ),
    service: RecommendationService = Depends(get_recommendation_service),
) -> RecommendationAPIResponse:
    """Delegate recommendation generation to the preloaded RecommendationService."""
    cleaned_uid = user_id.strip()
    if not cleaned_uid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="user_id must not be empty.",
        )

    try:
        result = service.recommend_with_details(
            cleaned_uid,
            top_n=top_n,
            max_per_category=max_per_category,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    items: list[RecommendationItem] = []
    for row in result.recommendations.itertuples(index=False):
        items.append(
            RecommendationItem(
                item_id=str(row.item_id),
                title=str(row.title),
                category=_safe_str(row.category),
                brand=_safe_str(row.brand),
                price=float(row.price),
                score_type=str(row.score_type),  # type: ignore[arg-type]
                ranking_score=_safe_float(row.ranking_score),
                fallback_score=_safe_float(row.fallback_score),
                recommendation_sources=_parse_sources(row.recommendation_sources),
            )
        )

    return RecommendationAPIResponse(
        user_id=result.user_id,
        candidate_count=result.candidate_count,
        recommendation_count=len(items),
        is_cold_start=result.is_cold_start,
        recommendations=items,
        latency_ms=result.latency_ms,
    )
