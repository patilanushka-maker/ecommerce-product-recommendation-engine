"""FastAPI application entrypoint for the E-Commerce Product Recommendation Engine.

Run locally from project root:
    $env:PYTHONPATH="backend\\src;backend"
    backend\\.venv\\Scripts\\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure `recommender` package is importable when launched via uvicorn from project root
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _BACKEND_DIR / "src"
for _p in (str(_SRC_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from api.routes import health, items, recommendations, users
from recommender.config.settings import Settings, get_settings
from recommender.data.loader import load_users
from recommender.services import RecommendationService
from recommender.utils.logging import configure_logging


def create_app(
    *,
    settings: Settings | None = None,
    recommendation_service: RecommendationService | None = None,
    users_df=None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Initializes ``RecommendationService`` once via FastAPI lifespan so the
    LightGBM model and retrieval indexes are reused across all requests.
    """
    cfg = settings or get_settings()
    logger = configure_logging(level=cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if recommendation_service is not None:
            app.state.recommendation_service = recommendation_service
            app.state.service_ready = True
        else:
            try:
                app.state.recommendation_service = RecommendationService.from_artifacts(cfg)
                app.state.service_ready = True
                logger.info("RecommendationService initialized successfully during API startup.")
            except Exception as exc:  # pragma: no cover - defensive startup guard
                app.state.recommendation_service = None
                app.state.service_ready = False
                logger.error("Failed to initialize RecommendationService: %s", exc)

        if users_df is not None:
            app.state.users_df = users_df
        else:
            try:
                app.state.users_df = load_users(cfg.raw_users_path)
            except Exception as exc:  # pragma: no cover - defensive startup guard
                app.state.users_df = None
                logger.error("Failed to load synthetic users catalogue: %s", exc)

        yield

    application = FastAPI(
        title=health.APP_NAME,
        description=(
            "REST API exposing the hybrid E-Commerce Product Recommendation Engine "
            "(co-occurrence, TF-IDF, FAISS, popularity, LightGBM LambdaMART, and post-processing)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # Local-development CORS restricted to configured origins (never wildcard '*')
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled API error on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    application.include_router(health.router)
    application.include_router(recommendations.router)
    application.include_router(items.router)
    application.include_router(users.router)

    return application


app = create_app()
