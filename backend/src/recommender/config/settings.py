"""Application configuration loaded from environment variables with validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values, load_dotenv

from recommender.config.constants import (
    DEFAULT_RANDOM_SEED,
    VALID_APP_ENVS,
    VALID_LOG_LEVELS,
)
from recommender.utils.paths import get_project_root, resolve_project_path
from recommender.utils.validation import (
    validate_choice,
    validate_int_range,
    validate_non_negative_weights,
    validate_probability,
)


def _parse_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {key} must be an integer, got '{raw}'.") from exc


def _parse_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {key} must be a float, got '{raw}'.") from exc


def _parse_csv_list(env: Mapping[str, str], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    items = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the E-Commerce Product Recommendation Engine."""

    # Core application
    app_env: str
    log_level: str
    random_seed: int
    project_root: Path

    # Data paths
    data_raw_dir: Path
    data_processed_dir: Path
    data_sample_dir: Path
    sqlite_db_path: Path

    # Artifact paths
    artifacts_dir: Path
    models_dir: Path
    indexes_dir: Path
    features_dir: Path
    evaluation_dir: Path

    # Recommendation defaults
    default_top_k: int
    max_top_k: int
    default_epsilon: float
    max_items_per_category: int
    max_items_per_brand: int
    cooccurrence_max_neighbors: int
    faiss_vector_dim: int

    # Candidate fusion weights
    weight_cooccurrence: float
    weight_tfidf: float
    weight_faiss: float
    weight_popularity: float

    # API settings
    api_host: str
    api_port: int
    cors_allowed_origins: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate all critical configuration constraints."""
        validate_choice(self.app_env, VALID_APP_ENVS, "app_env")
        validate_choice(self.log_level, VALID_LOG_LEVELS, "log_level")
        validate_int_range(self.random_seed, "random_seed", min_value=0)
        validate_int_range(self.max_top_k, "max_top_k", min_value=1, max_value=500)
        validate_int_range(
            self.default_top_k,
            "default_top_k",
            min_value=1,
            max_value=self.max_top_k,
        )
        validate_probability(self.default_epsilon, "default_epsilon")
        validate_int_range(
            self.max_items_per_category, "max_items_per_category", min_value=1
        )
        validate_int_range(self.max_items_per_brand, "max_items_per_brand", min_value=1)
        validate_int_range(
            self.cooccurrence_max_neighbors,
            "cooccurrence_max_neighbors",
            min_value=1,
            max_value=500,
        )
        validate_int_range(
            self.faiss_vector_dim,
            "faiss_vector_dim",
            min_value=2,
            max_value=1024,
        )
        validate_non_negative_weights(self.fusion_weights, name="fusion_weights")
        validate_int_range(self.api_port, "api_port", min_value=1, max_value=65535)
        if not self.api_host.strip():
            raise ValueError("api_host must not be empty.")

    @property
    def raw_users_path(self) -> Path:
        """Path to raw users CSV."""
        return self.data_raw_dir / "users.csv"

    @property
    def raw_events_path(self) -> Path:
        """Path to raw interaction events CSV."""
        return self.data_raw_dir / "events.csv"

    @property
    def raw_items_path(self) -> Path:
        """Path to raw product catalog CSV."""
        return self.data_raw_dir / "items.csv"

    @property
    def ranker_model_path(self) -> Path:
        """Path to trained LightGBM LambdaMART model artifact."""
        return self.models_dir / "lambdamart_model.txt"

    @property
    def feature_manifest_path(self) -> Path:
        """Path to feature manifest JSON linking training and inference."""
        return self.models_dir / "feature_manifest.json"

    @property
    def faiss_index_path(self) -> Path:
        """Path to serialized FAISS similarity index."""
        return self.indexes_dir / "faiss_items.index"

    @property
    def item_cooccurrence_path(self) -> Path:
        """Path to serialized item-item co-occurrence Parquet artifact."""
        return self.features_dir / "item_cooccurrence.parquet"

    @property
    def fusion_weights(self) -> dict[str, float]:
        """Raw configured candidate fusion weights."""
        return {
            "cooccurrence": self.weight_cooccurrence,
            "tfidf": self.weight_tfidf,
            "faiss": self.weight_faiss,
            "popularity": self.weight_popularity,
        }

    @property
    def normalized_fusion_weights(self) -> dict[str, float]:
        """Candidate fusion weights normalized to sum to 1.0."""
        raw = self.fusion_weights
        total = sum(raw.values())
        return {key: val / total for key, val in raw.items()}

    @property
    def hybrid_source_weights(self) -> dict[str, float]:
        """Normalized weights keyed by hybrid source labels (cooccurrence, content, faiss, popularity)."""
        norm = self.normalized_fusion_weights
        return {
            "cooccurrence": norm["cooccurrence"],
            "content": norm["tfidf"],
            "faiss": norm["faiss"],
            "popularity": norm["popularity"],
        }

    @classmethod
    def from_env(
        cls,
        env_mapping: Mapping[str, str] | None = None,
        *,
        env_file: Path | None = None,
        project_root: Path | None = None,
    ) -> Settings:
        """Build a validated ``Settings`` object from environment variables.

        Args:
            env_mapping: Optional explicit mapping (useful for isolated unit tests).
                When omitted, loads ``.env`` (if present) and reads ``os.environ``.
            env_file: Optional path to a ``.env`` file to load.
            project_root: Optional override for repository root directory.
        """
        root = (project_root or get_project_root()).resolve()

        if env_mapping is not None:
            env: dict[str, str] = {k: v for k, v in env_mapping.items() if v is not None}
            if env_file is not None and env_file.exists():
                file_vals = {
                    k: v for k, v in dotenv_values(env_file).items() if v is not None
                }
                file_vals.update(env)
                env = file_vals
        else:
            default_env_path = env_file or (root / ".env")
            if default_env_path.exists():
                load_dotenv(dotenv_path=default_env_path, override=False)
            env = dict(os.environ)

        artifacts_dir = resolve_project_path(
            env.get("ARTIFACTS_DIR", "artifacts"), base_dir=root
        )

        return cls(
            app_env=env.get("APP_ENV", "development").strip().lower(),
            log_level=env.get("LOG_LEVEL", "INFO").strip().upper(),
            random_seed=_parse_int(env, "RANDOM_SEED", DEFAULT_RANDOM_SEED),
            project_root=root,
            data_raw_dir=resolve_project_path(
                env.get("DATA_RAW_DIR", "data/raw"), base_dir=root
            ),
            data_processed_dir=resolve_project_path(
                env.get("DATA_PROCESSED_DIR", "data/processed"), base_dir=root
            ),
            data_sample_dir=resolve_project_path(
                env.get("DATA_SAMPLE_DIR", "data/sample"), base_dir=root
            ),
            sqlite_db_path=resolve_project_path(
                env.get("SQLITE_DB_PATH", "data/processed/recommender.db"),
                base_dir=root,
            ),
            artifacts_dir=artifacts_dir,
            models_dir=resolve_project_path(
                env.get("MODELS_DIR", str(artifacts_dir / "models")), base_dir=root
            ),
            indexes_dir=resolve_project_path(
                env.get("INDEXES_DIR", str(artifacts_dir / "indexes")), base_dir=root
            ),
            features_dir=resolve_project_path(
                env.get("FEATURES_DIR", str(artifacts_dir / "features")), base_dir=root
            ),
            evaluation_dir=resolve_project_path(
                env.get("EVALUATION_DIR", str(artifacts_dir / "evaluation")),
                base_dir=root,
            ),
            default_top_k=_parse_int(env, "DEFAULT_TOP_K", 10),
            max_top_k=_parse_int(env, "MAX_TOP_K", 100),
            default_epsilon=_parse_float(env, "DEFAULT_EPSILON", 0.10),
            max_items_per_category=_parse_int(env, "MAX_ITEMS_PER_CATEGORY", 3),
            max_items_per_brand=_parse_int(env, "MAX_ITEMS_PER_BRAND", 2),
            cooccurrence_max_neighbors=_parse_int(env, "COOCCURRENCE_MAX_NEIGHBORS", 20),
            faiss_vector_dim=_parse_int(env, "FAISS_VECTOR_DIM", 64),
            weight_cooccurrence=_parse_float(
                env,
                "COOCCURRENCE_WEIGHT",
                _parse_float(env, "WEIGHT_COOCCURRENCE", 0.30),
            ),
            weight_tfidf=_parse_float(
                env,
                "CONTENT_WEIGHT",
                _parse_float(env, "WEIGHT_TFIDF", 0.30),
            ),
            weight_faiss=_parse_float(
                env,
                "FAISS_WEIGHT",
                _parse_float(env, "WEIGHT_FAISS", 0.20),
            ),
            weight_popularity=_parse_float(
                env,
                "POPULARITY_WEIGHT",
                _parse_float(env, "WEIGHT_POPULARITY", 0.20),
            ),
            api_host=env.get("API_HOST", "127.0.0.1").strip(),
            api_port=_parse_int(env, "API_PORT", 8000),
            cors_allowed_origins=_parse_csv_list(
                env,
                "CORS_ALLOWED_ORIGINS",
                ("http://localhost:5173", "http://127.0.0.1:5173"),
            ),
        )


_CACHED_SETTINGS: Settings | None = None


def get_settings(*, reload: bool = False) -> Settings:
    """Return cached application settings, reloading from environment if requested."""
    global _CACHED_SETTINGS
    if _CACHED_SETTINGS is None or reload:
        _CACHED_SETTINGS = Settings.from_env()
    return _CACHED_SETTINGS
