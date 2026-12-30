"""Synthetic user listing route."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, Query

from api.dependencies import get_users_dataframe
from api.schemas.user import UserListResponse, UserRecord

router = APIRouter(tags=["Users"])


def _safe_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


@router.get("/users", response_model=UserListResponse, summary="List synthetic users")
def list_users(
    skip: int = Query(default=0, ge=0, description="Number of users to skip"),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum users to return"),
    users_df: pd.DataFrame = Depends(get_users_dataframe),
) -> UserListResponse:
    """Return available synthetic user identifiers and non-PII metadata."""
    total = int(len(users_df))
    page = users_df.iloc[skip : skip + limit]
    users = [
        UserRecord(
            user_id=str(row.user_id),
            age_group=_safe_str(getattr(row, "age_group", None)),
            location=_safe_str(getattr(row, "location", None)),
            registration_date=_safe_str(getattr(row, "registration_date", None)),
        )
        for row in page.itertuples(index=False)
    ]
    return UserListResponse(total=total, skip=skip, limit=limit, users=users)
