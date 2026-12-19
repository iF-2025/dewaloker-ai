import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from dewaloker_ai import __version__
from dewaloker_ai.api.cv import router as cv_router
from dewaloker_ai.api.extraction import router as extraction_router
from dewaloker_ai.api.routes import api_router, health_router
from dewaloker_ai.api.tidy import router as tidy_router
from dewaloker_ai.api.validation import router as validation_router
from dewaloker_ai.core.config import Settings, get_settings
from dewaloker_ai.core.logging import configure_logging
from dewaloker_ai.llm import build_tidier


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("dewaloker_ai")

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
            application.state.http_client = client
            application.state.llm = build_tidier(settings, client)
            logger.info("service started")
            yield
            logger.info("service stopped")

    application = FastAPI(
        title="Dewaloker AI",
        version=__version__,
        description="Source-backed extraction of Indonesian job vacancies from text and posters.",
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.app_env != "production" else None,
        lifespan=lifespan,
    )
    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=[str(origin).rstrip("/") for origin in settings.cors_origins],
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Authorization"],
        )

    @application.middleware("http")
    async def request_context(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started = perf_counter()
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        logger.info(
            "%s %s %d request_id=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            request.state.request_id,
            (perf_counter() - started) * 1000,
        )
        return response

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled exception type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Internal server error"}},
            headers={"X-Request-ID": getattr(request.state, "request_id", uuid4().hex)},
        )

    application.include_router(health_router)
    application.include_router(api_router)
    application.include_router(extraction_router)
    application.include_router(cv_router)
    application.include_router(validation_router)
    application.include_router(tidy_router)
    return application


app = create_app()
