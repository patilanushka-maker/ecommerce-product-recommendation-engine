"""Pydantic schemas for the FastAPI backend."""

from api.schemas.common import ErrorResponse, HealthResponse
from api.schemas.product import ProductItem, ProductListResponse
from api.schemas.recommendation import RecommendationAPIResponse, RecommendationItem
from api.schemas.user import UserListResponse, UserRecord

__all__ = [
    "ErrorResponse",
    "HealthResponse",
    "ProductItem",
    "ProductListResponse",
    "RecommendationAPIResponse",
    "RecommendationItem",
    "UserListResponse",
    "UserRecord",
]
