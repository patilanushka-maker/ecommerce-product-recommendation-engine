"""Unit tests for application settings and configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from recommender.config.constants import (
    DEFAULT_EVENT_WEIGHTS,
    EVENTS_REQUIRED_COLUMNS,
    ITEMS_REQUIRED_COLUMNS,
    SUPPORTED_EVENT_TYPES,
)
from recommender.config.settings import Settings, get_settings


def test_default_settings_load_cleanly(tmp_path: Path) -> None:
    """Default environment mapping should produce valid settings anchored to root."""
    settings = Settings.from_env(env_mapping={}, project_root=tmp_path)

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.random_seed == 42
    assert settings.default_top_k == 10
    assert settings.max_top_k == 100
    assert settings.default_epsilon == pytest.approx(0.10)
    assert settings.data_raw_dir == (tmp_path / "data" / "raw").resolve()
    assert settings.sqlite_db_path == (tmp_path / "data" / "processed" / "recommender.db").resolve()
    assert settings.ranker_model_path == (tmp_path / "artifacts" / "models" / "lambdamart_model.txt").resolve()
    assert sum(settings.normalized_fusion_weights.values()) == pytest.approx(1.0)


def test_settings_from_env_overrides(tmp_path: Path) -> None:
    """Custom environment variables should override defaults properly."""
    env = {
        "APP_ENV": "testing",
        "LOG_LEVEL": "debug",
        "RANDOM_SEED": "7",
        "DEFAULT_TOP_K": "5",
        "MAX_TOP_K": "50",
        "DEFAULT_EPSILON": "0.25",
        "WEIGHT_COOCCURRENCE": "2.0",
        "WEIGHT_TFIDF": "1.0",
        "WEIGHT_FAISS": "1.0",
        "WEIGHT_POPULARITY": "0.0",
        "API_PORT": "8080",
        "CORS_ALLOWED_ORIGINS": "http://localhost:3000, http://localhost:5173",
    }
    settings = Settings.from_env(env_mapping=env, project_root=tmp_path)

    assert settings.app_env == "testing"
    assert settings.log_level == "DEBUG"
    assert settings.random_seed == 7
    assert settings.default_top_k == 5
    assert settings.api_port == 8080
    assert settings.cors_allowed_origins == (
        "http://localhost:3000",
        "http://localhost:5173",
    )
    assert settings.normalized_fusion_weights["cooccurrence"] == pytest.approx(0.5)
    assert settings.normalized_fusion_weights["popularity"] == pytest.approx(0.0)


def test_settings_loads_env_file(tmp_path: Path) -> None:
    """Settings.from_env should read values from an explicit .env file."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("DEFAULT_TOP_K=15\nDEFAULT_EPSILON=0.15\n", encoding="utf-8")

    settings = Settings.from_env(
        env_mapping={}, env_file=env_file, project_root=tmp_path
    )
    assert settings.default_top_k == 15
    assert settings.default_epsilon == pytest.approx(0.15)


@pytest.mark.parametrize(
    "bad_env",
    [
        {"APP_ENV": "staging"},
        {"LOG_LEVEL": "VERBOSE"},
        {"RANDOM_SEED": "-1"},
        {"DEFAULT_TOP_K": "0"},
        {"DEFAULT_TOP_K": "200", "MAX_TOP_K": "100"},
        {"DEFAULT_EPSILON": "-0.1"},
        {"DEFAULT_EPSILON": "1.5"},
        {"MAX_ITEMS_PER_CATEGORY": "0"},
        {"MAX_ITEMS_PER_BRAND": "0"},
        {"WEIGHT_COOCCURRENCE": "-0.5"},
        {
            "WEIGHT_COOCCURRENCE": "0",
            "WEIGHT_TFIDF": "0",
            "WEIGHT_FAISS": "0",
            "WEIGHT_POPULARITY": "0",
        },
        {"API_PORT": "70000"},
        {"API_HOST": "   "},
        {"DEFAULT_TOP_K": "not-an-int"},
        {"DEFAULT_EPSILON": "not-a-float"},
        {"DATA_RAW_DIR": "../../outside_project"},
    ],
)
def test_invalid_settings_raise_value_error(
    tmp_path: Path, bad_env: dict[str, str]
) -> None:
    """Invalid configuration values or traversal paths must raise ValueError."""
    with pytest.raises(ValueError):
        Settings.from_env(env_mapping=bad_env, project_root=tmp_path)


def test_get_settings_returns_cached_instance() -> None:
    """get_settings should return a valid cached Settings object."""
    first = get_settings(reload=True)
    second = get_settings()
    assert first is second
    assert first.project_root.exists()


def test_application_constants() -> None:
    """Core domain constants should match project specification."""
    assert SUPPORTED_EVENT_TYPES == ("view", "cart", "purchase")
    assert DEFAULT_EVENT_WEIGHTS == {"view": 1.0, "cart": 3.0, "purchase": 5.0}
    assert EVENTS_REQUIRED_COLUMNS == ("user_id", "item_id", "event", "ts")
    assert ITEMS_REQUIRED_COLUMNS == (
        "item_id",
        "title",
        "category",
        "brand",
        "price",
        "desc_text",
        "tags",
    )
