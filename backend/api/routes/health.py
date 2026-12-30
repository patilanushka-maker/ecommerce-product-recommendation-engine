"""Health check route."""

from __future__ import annotations

from fastapi import APIRouter, Request

from api.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])

APP_NAME = "E-Commerce Product Recommendation Engine API"


@router.get("/health", response_model=HealthResponse, summary="Check API and service health")
def health_check(request: Request) -> HealthResponse:
    """Return API status and whether the recommendation service initialized cleanly."""
    service_ready = bool(
        getattr(request.app.state, "service_ready", False)
        and getattr(request.app.state, "recommendation_service", None) is not None
    )
    return HealthResponse(
        status="ok" if service_ready else "degraded",
        app_name=APP_NAME,
        service_ready=service_ready,
    )
