"""Pydantic schemas for synthetic user listing endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class UserRecord(BaseModel):
    """Synthetic user record (no real customer PII)."""

    user_id: str = Field(..., min_length=1)
    age_group: str | None = None
    location: str | None = None
    registration_date: str | None = None


class UserListResponse(BaseModel):
    """Paginated synthetic user listing response."""

    total: int = Field(..., ge=0)
    skip: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    users: list[UserRecord]
