from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from dewaloker_ai.cv import CV_MIME, MAX_CV_BYTES, CVInputError, CVReview, read_cv, review_cv

router = APIRouter(prefix="/api/v1", tags=["cv"])
slots = BoundedSemaphore(2)


def analyze(data: bytes, mime: str) -> CVReview:
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "Analisis CV sedang sibuk. Coba lagi sebentar.")
    try:
        return review_cv(read_cv(data, mime))
    except CVInputError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        slots.release()


@router.post("/review-cv", response_model=CVReview)
async def review(request: Request) -> CVReview:
    mime = request.headers.get("content-type", "").partition(";")[0].lower()
    if mime not in CV_MIME:
        raise HTTPException(415, "Gunakan PDF, DOCX, atau TXT.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_CV_BYTES:
            raise HTTPException(413, "Ukuran CV maksimal 5 MB.")
        body.extend(chunk)
    return await run_in_threadpool(analyze, bytes(body), mime)
