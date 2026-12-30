"""Application-wide constants for the E-Commerce Product Recommendation Engine."""

from __future__ import annotations

from typing import Final

# Supported user interaction event types
EVENT_VIEW: Final[str] = "view"
EVENT_CART: Final[str] = "cart"
EVENT_PURCHASE: Final[str] = "purchase"
SUPPORTED_EVENT_TYPES: Final[tuple[str, ...]] = (
    EVENT_VIEW,
    EVENT_CART,
    EVENT_PURCHASE,
)

# Default implicit feedback weights
DEFAULT_EVENT_WEIGHTS: Final[dict[str, float]] = {
    EVENT_VIEW: 1.0,
    EVENT_CART: 3.0,
    EVENT_PURCHASE: 5.0,
}

# Required dataset schemas
USERS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "user_id",
    "age_group",
    "location",
    "registration_date",
)

EVENTS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "user_id",
    "item_id",
    "event",
    "ts",
)

ITEMS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "item_id",
    "title",
    "category",
    "brand",
    "price",
    "desc_text",
    "tags",
)

# Environment & logging constants
VALID_APP_ENVS: Final[tuple[str, ...]] = ("development", "testing", "production")
VALID_LOG_LEVELS: Final[tuple[str, ...]] = (
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
)

# Reproducibility default
DEFAULT_RANDOM_SEED: Final[int] = 42
