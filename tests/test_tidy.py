import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dewaloker_ai.core.config import Settings
from dewaloker_ai.llm import (
    GeminiTidier,
    TidyInput,
    TidyRejected,
    TidyResult,
    TidyUnavailable,
    build_tidier,
    unsupported_by_source,
)
from dewaloker_ai.main import create_app

SOURCE = (
    "Persyaratan: minimal SMA, bisa Excel, pengalaman 2 tahun.\n"
    "Kirim CV ke karier@contoh.example atau WhatsApp 0812-3456-7890."
)
BODY = {
    "source_text": SOURCE,
    "requirements": "minimal SMA, bisa Excel, pengalaman 2 tahun",
    "application": "Kirim CV ke karier@contoh.example",
}


class FakeTidier:
    def __init__(self, result: TidyResult | Exception) -> None:
        self.result = result
        self.calls = 0

    async def tidy(self, payload: TidyInput) -> TidyResult:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@contextmanager
def app_client(tidier: FakeTidier) -> Iterator[TestClient]:
    application = create_app(Settings(app_env="test", _env_file=None))
    with TestClient(application) as client:
        application.state.llm = tidier
        yield client


def test_disabled_by_default() -> None:
    settings = Settings(app_env="test", _env_file=None)
    assert settings.llm_available is False
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/tidy", json=BODY)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "llm_disabled"
        assert "tidy" not in client.get("/api/v1/capabilities").json()["features"]


@pytest.mark.parametrize(
    ("enabled", "key"), [(True, None), (True, SecretStr("  ")), (False, SecretStr("k"))]
)
def test_needs_flag_and_key(enabled: bool, key: SecretStr | None) -> None:
    settings = Settings(app_env="test", llm_enabled=enabled, gemini_api_key=key, _env_file=None)
    assert settings.llm_available is False


def test_gemini_key_is_loaded_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    settings = Settings(app_env="test", _env_file=None)
    assert settings.llm_available is True
    assert settings.llm_model == "gemini-3.5-flash-lite"
    with TestClient(create_app(settings)) as client:
        assert "tidy" in client.get("/api/v1/capabilities").json()["features"]


def test_success_and_capability() -> None:
    result = TidyResult(
        requirements="- Minimal SMA\n- Bisa Excel", application="Kirim CV ke karier@contoh.example"
    )
    with app_client(FakeTidier(result)) as client:
        assert client.post("/api/v1/tidy", json=BODY).json() == result.model_dump()
        assert "tidy" in client.get("/api/v1/capabilities").json()["features"]


def test_rejects_empty_and_extra_fields() -> None:
    with app_client(FakeTidier(TidyResult(requirements="", application=""))) as client:
        assert client.post("/api/v1/tidy", json={"source_text": SOURCE}).status_code == 422
        assert client.post("/api/v1/tidy", json={**BODY, "role": "admin"}).status_code == 422


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (TidyUnavailable("timeout"), 502, "llm_unavailable"),
        (TidyRejected("x"), 422, "llm_rejected"),
    ],
)
def test_failures_are_clean(error: Exception, status: int, code: str) -> None:
    with app_client(FakeTidier(error)) as client:
        response = client.post("/api/v1/tidy", json=BODY)
        assert response.status_code == status
        assert response.json()["detail"]["code"] == code


def test_invented_contact_or_number_is_flagged() -> None:
    good = TidyResult(requirements="- Pengalaman 2 tahun", application="WA 0812 3456 7890")
    assert unsupported_by_source(SOURCE, good) is None
    fake_mail = TidyResult(requirements="", application="Kirim ke hr@lain.example")
    assert unsupported_by_source(SOURCE, fake_mail) is not None
    fake_number = TidyResult(requirements="- Pengalaman 5 tahun", application="")
    assert unsupported_by_source(SOURCE, fake_number) is not None


def run_gemini(handler: Callable[[httpx.Request], httpx.Response]) -> TidyResult:
    settings = Settings(
        app_env="test", llm_enabled=True, gemini_api_key=SecretStr(" test-key "), _env_file=None
    )

    async def send() -> TidyResult:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tidier = build_tidier(settings, client)
            assert isinstance(tidier, GeminiTidier)
            return await tidier.tidy(TidyInput(**BODY))

    return asyncio.run(send())


def gemini_result(text: str, finish_reason: str = "STOP") -> dict[str, Any]:
    return {"candidates": [{"finishReason": finish_reason, "content": {"parts": [{"text": text}]}}]}


def test_gemini_tidier_sends_structured_request() -> None:
    good = TidyResult(requirements="- Minimal SMA", application="Kirim CV ke karier@contoh.example")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
        assert not request.url.query
        assert request.headers["x-goog-api-key"] == "test-key"
        body = json.loads(request.content)
        assert body["systemInstruction"]["parts"][0]["text"]
        assert json.loads(body["contents"][0]["parts"][0]["text"]) == BODY
        config = body["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"] == TidyResult.model_json_schema()
        return httpx.Response(200, json=gemini_result(good.model_dump_json()))

    assert run_gemini(handler) == good


@pytest.mark.parametrize(
    "body",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        gemini_result('{"requirements":"","application":""}', "MAX_TOKENS"),
        gemini_result('{"requirements": []}'),
        gemini_result('{"requirements":"","application":"Kirim ke hr@lain.example"}'),
    ],
)
def test_gemini_tidier_rejects_invalid_or_unsupported_output(body: dict[str, Any]) -> None:
    with pytest.raises(TidyRejected):
        run_gemini(lambda _: httpx.Response(200, json=body))


@pytest.mark.parametrize(("status", "attempts"), [(403, 1), (429, 2), (503, 2), (None, 2)])
def test_gemini_tidier_maps_provider_errors(status: int | None, attempts: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if status is None:
            raise httpx.ConnectTimeout("test timeout", request=request)
        return httpx.Response(status)

    with pytest.raises(TidyUnavailable):
        run_gemini(handler)
    assert calls == attempts
