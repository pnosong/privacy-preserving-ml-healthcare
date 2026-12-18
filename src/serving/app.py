"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.serving.config import Settings, get_settings
from src.serving.middleware import RequestContextMiddleware
from src.serving.model_registry import ModelRegistry
from src.serving.routes import health, meta, predict

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Can be called with explicit settings (tests) or fall back to env vars.
    """
    if settings is None:
        settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        logging.basicConfig(
            level=getattr(logging, settings.log_level.upper(), logging.INFO),
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
        )
        app.state.settings = settings
        app.state.registry = ModelRegistry(settings.artifacts_dir)
        logger.info(
            f"PPML Serving API v{settings.app_version} started — "
            f"{app.state.registry.count} artifacts available"
        )
        yield
        # Shutdown (nothing to clean up in Phase 0)

    app = FastAPI(
        title="PPML Serving API",
        description=(
            "Privacy-preserving ML model serving for MIMIC-IV clinical predictions. "
            "Supports 13 prediction targets, 4 model types, and 6 anonymisation levels."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    # --- Middleware ---
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Permissive in Phase 0; tighten with auth later
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)

    # --- Routes ---
    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(meta.router)

    # --- Prometheus metrics (optional) ---
    try:
        from prometheus_fastapi_instrumentator import Instrumentator

        Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    except ImportError:
        logger.info("prometheus-fastapi-instrumentator not installed; /metrics disabled")

    return app
