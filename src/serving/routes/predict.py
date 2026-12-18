"""POST /predict — the main inference endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.serving.inference import predict
from src.serving.schemas import PredictRequest, PredictResponse

router = APIRouter(tags=["inference"])


@router.post("/predict", response_model=PredictResponse)
async def predict_endpoint(body: PredictRequest, request: Request) -> PredictResponse:
    """Accept patient features and return a risk prediction.

    The request specifies which target, model type, and anonymisation level
    to use.  The corresponding model artifact is loaded (lazily, cached) from
    the artifact registry.
    """
    registry = request.app.state.registry

    # Look up the requested model artifact
    if not registry.has(body.target, body.model_type, body.anonymisation_level):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No artifact found for target='{body.target}', "
                f"model_type='{body.model_type}', "
                f"anonymisation_level='{body.anonymisation_level}'. "
                f"Use GET /models to list available artifacts."
            ),
        )

    try:
        loaded = registry.get(body.target, body.model_type, body.anonymisation_level)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}")

    result = predict(body.features, loaded)

    return PredictResponse(
        prediction=result.prediction,
        probability=result.probability,
        model_version=loaded.metadata.artifact_version,
        target=body.target,
        model_type=body.model_type,
        anonymisation_level=body.anonymisation_level,
        request_id=getattr(request.state, "request_id", ""),
        latency_ms=result.latency_ms,
    )
