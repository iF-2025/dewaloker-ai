import json

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from dewaloker_ai.extraction import Extraction, extract, has_multiple_positions
from dewaloker_ai.ocr import InvalidPoster, OCRUnavailable, read_poster

router = APIRouter(prefix="/api/v1", tags=["extraction"])
MAX_IMAGE = 5 * 1024 * 1024
MAX_JSON = 64 * 1024


class TextInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=10_000)


@router.post("/extract", response_model=Extraction)
async def process(request: Request) -> Extraction:
    mime = request.headers.get("content-type", "").partition(";")[0].lower()
    if mime not in {"application/json", "image/jpeg", "image/png"}:
        raise HTTPException(415, "Use JSON text or a JPG or PNG poster.")

    maximum = MAX_JSON if mime == "application/json" else MAX_IMAGE
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > maximum:
            raise HTTPException(413, "Source is too large.")
        body.extend(chunk)
    if mime == "application/json":
        try:
            text = TextInput.model_validate(json.loads(body)).text
        except (ValueError, ValidationError) as error:
            raise HTTPException(422, "Supply 1 to 10,000 characters of text.") from error
    else:
        try:
            text = await run_in_threadpool(read_poster, bytes(body))
        except InvalidPoster as error:
            raise HTTPException(422, str(error)) from error
        except OCRUnavailable as error:
            raise HTTPException(503, str(error)) from error

    if has_multiple_positions(text):
        raise HTTPException(422, {"code": "multiple_vacancies"})
    try:
        return await run_in_threadpool(extract, text)
    except (ValueError, OSError, RuntimeError):
        result = extract(text, mode="rules")
        result.warnings.append(
            "Model sedang tidak tersedia. Periksa hasil ekstraksi atau isi kolom secara manual."
        )
        return result
