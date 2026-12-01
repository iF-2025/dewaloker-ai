from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from dewaloker_ai.core.config import Settings
from dewaloker_ai.main import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Settings(app_env="test", _env_file=None))) as instance:
        yield instance


@pytest.mark.parametrize("path", ["/health/live", "/health/ready"])
def test_health(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert response.json() == {"service": "dewaloker-ai", "status": "ok"}
    assert len(response.headers["X-Request-ID"]) == 32
    assert response.headers["Cache-Control"] == "no-store"


def test_capabilities_lists_extraction(client: TestClient) -> None:
    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    assert response.json()["model_configured"] is True
    assert response.json()["features"] == ["text-extraction", "poster-ocr", "cv-review"]


def test_openapi(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/api/v1/capabilities" in response.json()["paths"]


def test_unknown_route(client: TestClient) -> None:
    assert client.get("/not-found").status_code == 404


def test_docs_disabled_in_production() -> None:
    with TestClient(create_app(Settings(app_env="production", _env_file=None))) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_cors_blocks_unspecified_origins(client: TestClient) -> None:
    response = client.options(
        "/health/live",
        headers={"Origin": "https://untrusted.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in response.headers


def test_explicit_cors_origin() -> None:
    settings = Settings(cors_origins=["http://localhost:3000"], _env_file=None)
    with TestClient(create_app(settings)) as client:
        response = client.get("/health/live", headers={"Origin": "http://localhost:3000"})
        assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_lifespan_client_is_closed() -> None:
    application = create_app(Settings(app_env="test", _env_file=None))
    with TestClient(application):
        assert not application.state.http_client.is_closed
    assert application.state.http_client.is_closed
