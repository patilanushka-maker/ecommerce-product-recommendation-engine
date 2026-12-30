"""Unified RecommendationService connecting candidate generation, ranking, and post-processing.

End-to-end online inference flow:
    1. Resolve historical interaction snapshot (never uses test-period data or labels).
    2. Generate hybrid candidates via Phase 10 ``generate_hybrid_candidates()``.
    3. Build exact 28 historical ranking features via Phase 11 ``build_ranking_features()``.
    4. Score candidates using the preloaded Phase 12 LightGBM booster (``predict_ranking_scores()``).
    5. Apply Phase 13 ``postprocess_recommendations()`` (seen filtering, invalid catalogue
       filtering, deduplication, category diversity, top-N, and popularity fallback with
       separated ``score_type``, ``ranking_score``, and ``fallback_score``).

Contains zero model training logic and zero FastAPI/HTTP code.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from recommender.candidates.cooccurrence import load_item_cooccurrence
from recommender.candidates.faiss_index import FaissIndexBundle, load_faiss_artifacts
from recommender.candidates.hybrid_candidate_generator import generate_hybrid_candidates
from recommender.candidates.popularity import load_product_popularity
from recommender.config.settings import Settings, get_settings
from recommender.data.loader import load_items
from recommender.features.interaction_features import build_interaction_features
from recommender.postprocessing import (
    POSTPROCESSED_COLUMNS,
    PostprocessingConfig,
    postprocess_recommendations,
)
from recommender.ranking.predictor import (
    LoadedRankingModel,
    load_ranking_model,
    predict_ranking_scores,
)
from recommender.ranking.ranking_features import (
    RANKING_FEATURE_COLUMNS,
    build_ranking_features,
)
from recommender.utils.validation import validate_int_range

_UNSET = object()


@dataclass(frozen=True)
class RecommendationResponse:
    """Structured output returned by ``RecommendationService.recommend_with_details``."""

    user_id: str
    recommendations: pd.DataFrame
    candidate_count: int
    is_cold_start: bool
    latency_ms: float


class RecommendationService:
    """Reusable in-memory recommendation service holding preloaded artifacts and model."""

    def __init__(
        self,
        *,
        items_df: pd.DataFrame,
        loaded_model: LoadedRankingModel,
        history_events_df: pd.DataFrame | None = None,
        history_interactions_df: pd.DataFrame | None = None,
        cooccurrence_df: pd.DataFrame | None = None,
        content_similarity_df: pd.DataFrame | None = None,
        faiss_bundle: FaissIndexBundle | None = None,
        popularity_df: pd.DataFrame | None = None,
        weights: Mapping[str, float] | None = None,
        default_top_n: int = 10,
        default_max_per_category: int | None = 3,
    ) -> None:
        # Validate model feature schema against Phase 11 ranking feature columns
        unknown_features = set(loaded_model.feature_names) - set(RANKING_FEATURE_COLUMNS)
        if unknown_features:
            raise ValueError(
                f"Loaded model expects unsupported ranking features: {sorted(unknown_features)}."
            )
        if len(loaded_model.feature_names) != len(RANKING_FEATURE_COLUMNS):
            raise ValueError(
                f"Loaded model expects {len(loaded_model.feature_names)} features, "
                f"but inference pipeline provides {len(RANKING_FEATURE_COLUMNS)}."
            )

        # Validate default post-processing config
        PostprocessingConfig(
            top_n=default_top_n,
            max_per_category=default_max_per_category,
        )

        self.items_df = items_df.copy()
        self.loaded_model = loaded_model
        self.history_events_df = (
            history_events_df.copy()
            if history_events_df is not None
            else pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
        )
        if history_interactions_df is not None:
            self.history_interactions_df = history_interactions_df.copy()
        elif not self.history_events_df.empty:
            self.history_interactions_df = build_interaction_features(self.history_events_df)
        else:
            self.history_interactions_df = pd.DataFrame(
                columns=["user_id", "item_id", "interaction_strength"]
            )

        self.cooccurrence_df = cooccurrence_df
        self.content_similarity_df = content_similarity_df
        self.faiss_bundle = faiss_bundle
        self.popularity_df = popularity_df
        self.weights = dict(weights) if weights is not None else None
        self.default_top_n = default_top_n
        self.default_max_per_category = default_max_per_category

    @classmethod
    def from_artifacts(
        cls,
        settings: Settings | None = None,
        *,
        models_dir: Path | str | None = None,
    ) -> RecommendationService:
        """Instantiate a ready-to-serve ``RecommendationService`` from saved project artifacts.

        Loads only training-period historical data, catalogue metadata, retrieval
        artifacts, and the trained LightGBM booster. Never accesses test-period data
        or offline ranking training/validation Parquet files.
        """
        cfg = settings or get_settings()

        items_df = load_items(cfg.raw_items_path)
        train_events_path = cfg.data_processed_dir / "train_events.parquet"
        if not train_events_path.exists():
            raise FileNotFoundError(
                f"Historical training events not found: '{train_events_path}'."
            )
        history_events_df = pd.read_parquet(train_events_path)

        interactions_path = cfg.data_processed_dir / "interaction_features.parquet"
        history_interactions_df = (
            pd.read_parquet(interactions_path) if interactions_path.exists() else None
        )

        cooccurrence_df = (
            load_item_cooccurrence(cfg.item_cooccurrence_path)
            if cfg.item_cooccurrence_path.exists()
            else None
        )
        content_sim_path = cfg.features_dir / "item_content_similarity.parquet"
        content_similarity_df = (
            pd.read_parquet(content_sim_path) if content_sim_path.exists() else None
        )
        popularity_path = cfg.features_dir / "product_popularity.parquet"
        popularity_df = (
            load_product_popularity(popularity_path) if popularity_path.exists() else None
        )
        faiss_bundle = (
            load_faiss_artifacts(cfg.indexes_dir)
            if (cfg.indexes_dir / "product_faiss.index").exists()
            else None
        )

        loaded_model = load_ranking_model(models_dir or cfg.models_dir)

        return cls(
            items_df=items_df,
            loaded_model=loaded_model,
            history_events_df=history_events_df,
            history_interactions_df=history_interactions_df,
            cooccurrence_df=cooccurrence_df,
            content_similarity_df=content_similarity_df,
            faiss_bundle=faiss_bundle,
            popularity_df=popularity_df,
            weights=cfg.hybrid_source_weights,
            default_top_n=cfg.default_top_k,
            default_max_per_category=cfg.max_items_per_category,
        )

    def _resolve_history(
        self,
        history_events_df: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(events_df, interactions_df)`` for the current inference call."""
        if history_events_df is None:
            return self.history_events_df, self.history_interactions_df

        if history_events_df.empty:
            empty_events = pd.DataFrame(columns=["user_id", "item_id", "event", "ts"])
            empty_inter = pd.DataFrame(
                columns=["user_id", "item_id", "interaction_strength"]
            )
            return empty_events, empty_inter

        return history_events_df, build_interaction_features(history_events_df)

    def recommend_with_details(
        self,
        user_id: str,
        *,
        top_n: int | None = None,
        max_per_category: int | None | object = _UNSET,
        history_events_df: pd.DataFrame | None = None,
        candidate_pool_size: int = 20,
        per_source_limit: int = 30,
    ) -> RecommendationResponse:
        """Run the complete end-to-end recommendation pipeline and return details."""
        start_time = time.perf_counter()

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        effective_top_n = self.default_top_n if top_n is None else top_n
        effective_max_per_cat = (
            self.default_max_per_category
            if max_per_category is _UNSET
            else max_per_category
        )
        validate_int_range(candidate_pool_size, "candidate_pool_size", min_value=1)
        PostprocessingConfig(
            top_n=effective_top_n,
            max_per_category=effective_max_per_cat,  # type: ignore[arg-type]
        )

        uid = user_id.strip()
        active_events, active_interactions = self._resolve_history(history_events_df)

        user_has_history = (
            not active_interactions.empty
            and (active_interactions["user_id"].astype(str) == uid).any()
        )
        is_cold_start = not bool(user_has_history)

        # 1. Hybrid candidate generation (Phase 10)
        hybrid_candidates = generate_hybrid_candidates(
            uid,
            train_interactions_df=active_interactions,
            cooccurrence_df=self.cooccurrence_df,
            content_similarity_df=self.content_similarity_df,
            faiss_bundle=self.faiss_bundle,
            popularity_df=self.popularity_df,
            weights=self.weights,
            max_candidates=max(candidate_pool_size, effective_top_n),
            per_source_limit=per_source_limit,
        )
        candidate_count = int(len(hybrid_candidates))

        # 2 & 3. Ranking features (Phase 11) + LightGBM prediction (Phase 12)
        scored_candidates: pd.DataFrame | None = None
        if not hybrid_candidates.empty and not self.items_df.empty:
            ranking_features_df = build_ranking_features(
                hybrid_candidates,
                active_events,
                self.items_df,
                popularity_df=self.popularity_df,
            )
            # Preserve recommendation_sources metadata alongside the 28 model features
            ranking_features_df = ranking_features_df.merge(
                hybrid_candidates[["user_id", "item_id", "recommendation_sources"]],
                on=["user_id", "item_id"],
                how="left",
            )
            scored_candidates = predict_ranking_scores(
                ranking_features_df,
                self.loaded_model,
                score_column="ranking_score",
                sort_descending=True,
            )

        # 4. Recommendation post-processing (Phase 13)
        final_recs = postprocess_recommendations(
            uid,
            scored_candidates,
            self.items_df,
            train_interactions_df=active_interactions,
            popularity_df=self.popularity_df,
            top_n=effective_top_n,
            max_per_category=effective_max_per_cat,  # type: ignore[arg-type]
            score_column="ranking_score",
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return RecommendationResponse(
            user_id=uid,
            recommendations=final_recs[list(POSTPROCESSED_COLUMNS)],
            candidate_count=candidate_count,
            is_cold_start=is_cold_start,
            latency_ms=elapsed_ms,
        )

    def recommend(
        self,
        user_id: str,
        *,
        top_n: int | None = None,
        max_per_category: int | None | object = _UNSET,
        history_events_df: pd.DataFrame | None = None,
        candidate_pool_size: int = 20,
        per_source_limit: int = 30,
    ) -> pd.DataFrame:
        """Convenience wrapper returning the post-processed recommendations DataFrame."""
        return self.recommend_with_details(
            user_id,
            top_n=top_n,
            max_per_category=max_per_category,
            history_events_df=history_events_df,
            candidate_pool_size=candidate_pool_size,
            per_source_limit=per_source_limit,
        ).recommendations
