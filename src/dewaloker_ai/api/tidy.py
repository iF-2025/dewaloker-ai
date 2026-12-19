from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from dewaloker_ai.llm import Tidier, TidyInput, TidyRejected, TidyResult, TidyUnavailable

router = APIRouter(prefix="/api/v1", tags=["tidy"])


@router.post("/tidy", response_model=TidyResult)
async def tidy(payload: TidyInput, request: Request) -> TidyResult:
    """Suggest tidied requirements and application text, strictly from the source."""
    tidier: Tidier | None = getattr(request.app.state, "llm", None)
    if tidier is None:
        raise HTTPException(503, {"code": "llm_disabled", "message": "Fitur saran AI dimatikan."})
    if not payload.requirements and not payload.application:
        raise HTTPException(
            422, {"code": "nothing_to_tidy", "message": "Tidak ada teks untuk dirapikan."}
        )
    try:
        return await tidier.tidy(payload)
    except TidyUnavailable as exc:
        raise HTTPException(
            502, {"code": "llm_unavailable", "message": "Layanan saran AI tidak tersedia."}
        ) from exc
    except TidyRejected as exc:
        raise HTTPException(
            422, {"code": "llm_rejected", "message": "Saran AI tidak sesuai sumber dan dibuang."}
        ) from exc
