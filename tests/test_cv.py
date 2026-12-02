from fastapi.testclient import TestClient

from dewaloker_ai.core.config import Settings
from dewaloker_ai.main import create_app


def test_cv_uses_evidence_and_returns_no_raw_contact_information() -> None:
    text = (
        "Profil\nMengembangkan aplikasi web.\nPengalaman\n"
        "Membangun REST API dengan TypeScript, React, Git, dan Docker.\n"
        "Keterampilan\nPython, SQL, dan Tableau.\nHubungi photoshop@private.example."
    )
    with TestClient(create_app(Settings(app_env="test", _env_file=None))) as client:
        response = client.post(
            "/api/v1/review-cv", content=text, headers={"Content-Type": "text/plain"}
        )
        assert response.status_code == 200
        review = response.json()
        assert review["directions"][0]["name"] == "Pengembangan perangkat lunak"
        assert "TypeScript" in review["skills"]
        assert "Tableau" in review["skills"]
        assert "Photoshop" not in review["skills"]
        assert "photoshop@private.example" not in response.text
        assert (
            client.post(
                "/api/v1/review-cv", content=b"bad PDF", headers={"Content-Type": "application/pdf"}
            ).status_code
            == 422
        )
