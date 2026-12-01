from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    service: Literal["dewaloker-ai"] = "dewaloker-ai"
    status: Literal["ok"] = "ok"


class CapabilitiesResponse(BaseModel):
    service: Literal["dewaloker-ai"] = "dewaloker-ai"
    version: str
    model_configured: bool = True
    features: list[str] = Field(
        default_factory=lambda: ["text-extraction", "poster-ocr", "cv-review"]
    )
