import pytest
from pydantic import ValidationError

from dewaloker_ai.core.config import Settings


def test_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    assert Settings(_env_file=None).app_env == "test"


@pytest.mark.parametrize("value", ["staging-typo", ""])
def test_invalid_environment(value: str) -> None:
    with pytest.raises(ValidationError):
        Settings(app_env=value, _env_file=None)


def test_invalid_origin() -> None:
    with pytest.raises(ValidationError):
        Settings(cors_origins=["file:///etc/passwd"], _env_file=None)
