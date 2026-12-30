"""Unit tests for foundational utilities (logging, paths, validation)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from recommender.utils.logging import configure_logging, get_logger
from recommender.utils.paths import ensure_directory, get_project_root, resolve_project_path
from recommender.utils.validation import (
    validate_choice,
    validate_int_range,
    validate_non_negative_weights,
    validate_probability,
)


def test_get_project_root_points_to_repo() -> None:
    """get_project_root should resolve to the repository root containing backend/."""
    root = get_project_root()
    assert (root / "backend").is_dir()
    assert (root / "docs").is_dir()


def test_resolve_project_path_blocks_traversal(tmp_path: Path) -> None:
    """Relative paths escaping base_dir must be rejected by default."""
    safe = resolve_project_path("data/raw", base_dir=tmp_path)
    assert safe == (tmp_path / "data" / "raw").resolve()

    with pytest.raises(ValueError, match="escapes base directory"):
        resolve_project_path("../secret.txt", base_dir=tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        resolve_project_path("   ", base_dir=tmp_path)


def test_ensure_directory_creates_nested_path(tmp_path: Path) -> None:
    """ensure_directory should create missing parent directories."""
    target = tmp_path / "nested" / "dir"
    created = ensure_directory(target)
    assert created.is_dir()


def test_configure_logging_no_duplicate_handlers() -> None:
    """Calling configure_logging multiple times must not duplicate handlers."""
    logger = configure_logging(level="DEBUG", logger_name="recommender.test_logger")
    assert logger.level == logging.DEBUG
    initial_handlers = len(logger.handlers)
    assert initial_handlers == 1

    configure_logging(level="WARNING", logger_name="recommender.test_logger")
    assert logger.level == logging.WARNING
    assert len(logger.handlers) == initial_handlers

    child = get_logger("test_child")
    assert child.name == "recommender.test_child"


def test_configure_logging_rejects_invalid_level() -> None:
    """Invalid log level names must raise ValueError."""
    with pytest.raises(ValueError, match="Invalid log_level"):
        configure_logging(level="TRACE")


def test_validation_helpers() -> None:
    """Validation helpers should accept valid inputs and reject invalid ones."""
    assert validate_choice("INFO", ("DEBUG", "INFO"), "level") == "INFO"
    assert validate_int_range(5, "k", min_value=1, max_value=10) == 5
    assert validate_probability(0.0, "eps") == 0.0
    assert validate_probability(1.0, "eps") == 1.0
    assert validate_non_negative_weights({"a": 0.5, "b": 0.5}) == {"a": 0.5, "b": 0.5}

    with pytest.raises(ValueError):
        validate_int_range(True, "flag_as_int")
    with pytest.raises(ValueError):
        validate_probability(1.2, "eps")
    with pytest.raises(ValueError):
        validate_non_negative_weights({})
    with pytest.raises(ValueError):
        validate_non_negative_weights({"a": 0.0, "b": 0.0})
