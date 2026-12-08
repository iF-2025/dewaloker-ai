from fastapi import APIRouter, HTTPException, Request

from dewaloker_ai.generative import (
    GenerativeDisabled,
    GenerativeInvalid,
    GenerativeUnavailable,
    RefineInput,
    Refinement,
    refine,
)

router = APIRouter(prefix="/api/v1", tags=["generative"])


@router.post("/refine", response_model=Refinement)
async def refine_summary(data: RefineInput, request: Request) -> Refinement:
    settings = request.app.state.settings
    slot = request.app.state.generative_slot
    if not settings.generative_enabled:
        raise HTTPException(503, {"code": "generative_disabled"})
    if slot.locked():
        raise HTTPException(503, {"code": "generative_busy"})
    async with slot:
        try:
            return await refine(
                request.app.state.http_client,
                enabled=settings.generative_enabled,
                url=str(settings.generative_api_url) if settings.generative_api_url else None,
                key=settings.generative_api_key,
                model=settings.generative_model,
                data=data,
            )
        except GenerativeDisabled as error:
            raise HTTPException(503, {"code": "generative_disabled"}) from error
        except GenerativeInvalid as error:
            raise HTTPException(502, {"code": "generative_invalid_output"}) from error
        except GenerativeUnavailable as error:
            raise HTTPException(503, {"code": "generative_unavailable"}) from error
