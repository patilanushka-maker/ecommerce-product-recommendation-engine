"""FastAPI dependency providers for the preloaded RecommendationService and datasets."""

from __future__ import annotations

import pandas as pd
from fastapi import HTTPException, Request, status

from recommender.services import RecommendationService


def get_recommendation_service(request: Request) -> RecommendationService:
    """Return the initialized RecommendationService or raise 503 if unavailable."""
    service: RecommendationService | None = getattr(
        request.app.state, "recommendation_service", None
    )
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation service is currently unavailable.",
        )
    return service


def get_users_dataframe(request: Request) -> pd.DataFrame:
    """Return the loaded synthetic users DataFrame or raise 503 if unavailable."""
    users_df: pd.DataFrame | None = getattr(request.app.state, "users_df", None)
    if users_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User catalogue is currently unavailable.",
        )
    return users_df
