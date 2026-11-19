from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    service: Literal["dewaloker-ai"] = "dewaloker-ai"
    status: Literal["ok"] = "ok"


class CapabilitiesResponse(BaseModel):
    service: Literal["dewaloker-ai"] = "dewaloker-ai"
    version: str
    model_configured: Literal[False] = False
    features: list[str] = []
