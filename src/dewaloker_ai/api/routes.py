from fastapi import APIRouter, Request

from dewaloker_ai import __version__
from dewaloker_ai.schemas.health import CapabilitiesResponse, HealthResponse

health_router = APIRouter(prefix="/health", tags=["health"])
api_router = APIRouter(prefix="/api/v1", tags=["service"])


@health_router.get("/live", response_model=HealthResponse)
def live() -> HealthResponse:
    return HealthResponse()


@health_router.get("/ready", response_model=HealthResponse)
def ready() -> HealthResponse:
    # Service readiness stays available while extraction uses its rules fallback.
    return HealthResponse()


@api_router.get("/capabilities", response_model=CapabilitiesResponse)
def capabilities(request: Request) -> CapabilitiesResponse:
    response = CapabilitiesResponse(version=__version__)
    if request.app.state.settings.generative_enabled:
        response.features.append("generative-summary")
    return response
