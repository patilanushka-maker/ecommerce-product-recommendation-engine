"""Centralized logging configuration for the recommendation engine."""

from __future__ import annotations

import logging
import sys

from recommender.config.constants import VALID_LOG_LEVELS
from recommender.utils.validation import validate_choice

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: str = "INFO",
    logger_name: str = "recommender",
) -> logging.Logger:
    """Configure and return a structured console logger without duplicate handlers.

    Args:
        level: Standard Python logging level name (e.g. ``"INFO"``).
        logger_name: Root logger namespace to configure.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    normalized_level = validate_choice(
        level.strip().upper(), VALID_LOG_LEVELS, "log_level"
    )
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, normalized_level))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt=DEFAULT_LOG_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``recommender`` namespace."""
    if name == "recommender" or name.startswith("recommender."):
        return logging.getLogger(name)
    return logging.getLogger(f"recommender.{name}")
