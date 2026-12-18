"""GET /models — list available model artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.serving.schemas import ModelInfo, ModelsResponse

router = APIRouter(tags=["meta"])


@router.get("/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    """Return metadata for every model artifact available in the registry."""
    registry = request.app.state.registry
    items = [
        ModelInfo(
            target=m.target,
            model_type=m.model_type,
            anonymisation_level=m.anonymisation_level,
            environment_name=m.environment_name,
            feature_count=m.feature_count,
            auc_roc=m.training_metrics.get("auc_roc"),
        )
        for m in registry.list_available()
    ]
    return ModelsResponse(models=items, total=len(items))
