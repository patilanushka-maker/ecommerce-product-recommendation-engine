"""Pydantic schemas for recommendation endpoint responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    """Single recommended product with separated LightGBM and fallback score semantics."""

    item_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    category: str | None = None
    brand: str | None = None
    price: float = Field(..., gt=0.0)
    score_type: Literal["lightgbm", "popularity"]
    ranking_score: float | None = None
    fallback_score: float | None = None
    recommendation_sources: list[str] = Field(default_factory=list)


class RecommendationAPIResponse(BaseModel):
    """Top-level response for GET /recommend/{user_id}."""

    user_id: str = Field(..., min_length=1)
    candidate_count: int = Field(..., ge=0)
    recommendation_count: int = Field(..., ge=0)
    is_cold_start: bool
    recommendations: list[RecommendationItem]
    latency_ms: float = Field(..., ge=0.0)
