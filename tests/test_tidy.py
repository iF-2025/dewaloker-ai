import asyncio
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dewaloker_ai.core.config import Settings
from dewaloker_ai.llm import (
    ClaudeTidier,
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


def app_client(tidier: Any) -> TestClient:
    application = create_app(Settings(app_env="test", _env_file=None))
    client = TestClient(application)
    client.__enter__()
    application.state.llm = tidier
    return client


def test_disabled_by_default() -> None:
    settings = Settings(app_env="test", _env_file=None)
    assert settings.llm_available is False
    assert build_tidier(settings) is None
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/tidy", json=BODY)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "llm_disabled"
        assert "tidy" not in client.get("/api/v1/capabilities").json()["features"]


@pytest.mark.parametrize(
    ("enabled", "key"), [(True, None), (True, SecretStr("  ")), (False, SecretStr("k"))]
)
def test_needs_flag_and_key(enabled: bool, key: SecretStr | None) -> None:
    settings = Settings(app_env="test", llm_enabled=enabled, anthropic_api_key=key, _env_file=None)
    assert build_tidier(settings) is None


def test_enabled_with_key_builds_haiku_tidier() -> None:
    settings = Settings(
        app_env="test", llm_enabled=True, anthropic_api_key=SecretStr("test"), _env_file=None
    )
    tidier = build_tidier(settings)
    assert isinstance(tidier, ClaudeTidier)
    assert settings.llm_model == "claude-haiku-5-5"
    assert settings.llm_timeout_seconds == 30


def test_success_and_capability() -> None:
    result = TidyResult(
        requirements="- Minimal SMA\n- Bisa Excel", application="Kirim CV ke karier@contoh.example"
    )
    client = app_client(FakeTidier(result))
    assert client.post("/api/v1/tidy", json=BODY).json() == result.model_dump()
    assert "tidy" in client.get("/api/v1/capabilities").json()["features"]


def test_rejects_empty_and_extra_fields() -> None:
    client = app_client(FakeTidier(TidyResult(requirements="", application="")))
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
    client = app_client(FakeTidier(error))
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


class FakeMessages:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.kwargs: dict[str, Any] = {}

    async def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def claude(outcome: Any) -> tuple[ClaudeTidier, FakeMessages]:
    messages = FakeMessages(outcome)
    return ClaudeTidier(SimpleNamespace(messages=messages), "claude-haiku-5-5"), messages  # type: ignore[arg-type]


def test_claude_tidier_sends_structured_request() -> None:
    good = TidyResult(requirements="- Minimal SMA", application="Kirim CV ke karier@contoh.example")
    tidier, messages = claude(SimpleNamespace(stop_reason="end_turn", parsed_output=good))
    assert asyncio.run(tidier.tidy(TidyInput(**BODY))) == good
    assert messages.kwargs["model"] == "claude-haiku-5-5"
    assert messages.kwargs["output_format"] is TidyResult
    assert "thinking" not in messages.kwargs and "temperature" not in messages.kwargs
    assert "<sumber>" in messages.kwargs["messages"][0]["content"]


def test_claude_tidier_rejects_refusal_and_invention() -> None:
    tidier, _ = claude(SimpleNamespace(stop_reason="refusal", parsed_output=None))
    with pytest.raises(TidyRejected):
        asyncio.run(tidier.tidy(TidyInput(**BODY)))
    invented = TidyResult(requirements="", application="Kirim ke hr@lain.example")
    tidier, _ = claude(SimpleNamespace(stop_reason="end_turn", parsed_output=invented))
    with pytest.raises(TidyRejected):
        asyncio.run(tidier.tidy(TidyInput(**BODY)))


def test_claude_tidier_maps_provider_errors() -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    for error in (
        anthropic.APITimeoutError(request=request),
        anthropic.APIConnectionError(request=request),
        anthropic.RateLimitError("limit", response=httpx.Response(429, request=request), body=None),
        anthropic.InternalServerError(
            "boom", response=httpx.Response(500, request=request), body=None
        ),
    ):
        tidier, _ = claude(error)
        with pytest.raises(TidyUnavailable):
            asyncio.run(tidier.tidy(TidyInput(**BODY)))
