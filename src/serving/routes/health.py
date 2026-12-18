"""Health check endpoints: liveness + readiness."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.serving.schemas import HealthResponse

router = APIRouter(tags=["health"])

_start_time = time.time()


@router.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    """Liveness probe — always returns 200 if the process is alive."""
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """Readiness probe — 200 if at least one model is loadable, else 503."""
    registry = request.app.state.registry
    if registry.count > 0:
        return JSONResponse({"status": "ready", "models_available": registry.count})
    return JSONResponse(
        {"status": "not_ready", "detail": "No model artifacts found"},
        status_code=503,
    )
