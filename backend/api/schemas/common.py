"""Shared API response schemas (health and error payloads)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Safe health-check response without internal paths or secrets."""

    status: Literal["ok", "degraded"]
    app_name: str
    service_ready: bool


class ErrorResponse(BaseModel):
    """Safe structured API error response."""

    detail: str
