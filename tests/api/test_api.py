import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import _deps as deps
from api.main import create_app
from configs.settings import Settings, thresholds
from leafwitness.adapters.llm_client import LLMClient
from leafwitness.security.limits import RateLimiter
from leafwitness.services.diagnosis import DiagnosisService
from leafwitness.services.explain import ExplainService
from leafwitness.storage.database import History


class FakeModel:
    def __call__(self, x):
        return np.array([9.0, 0.0, 0.0]), np.ones((7, 7))


@pytest.fixture
def make(tmp_path, monkeypatch):
    def build(serverless=False, per_minute=100):
        base = deps.explain_service()
        app = create_app()
        app.dependency_overrides[deps.settings] = lambda: Settings(serverless=serverless)
        app.dependency_overrides[deps.explain_service] = lambda: ExplainService(
            base.retriever, LLMClient([]), tau=base.tau, min_overlap=0.5, budget_s=1)
        limiter = RateLimiter(per_minute)
        app.dependency_overrides[deps.limiter] = lambda: limiter
        db = History(tmp_path / "h.db", keep=3)
        monkeypatch.setattr(deps, "history", lambda: db)
        monkeypatch.setattr(deps, "diagnosis_service", lambda: DiagnosisService(FakeModel(), ["a", "b", "c"], thresholds()))
        return TestClient(app, raise_server_exceptions=False)
    return build


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def test_diagnose_round_trip(make, leaf):
    r = make().post("/api/diagnose", files={"file": ("l.png", png(leaf), "image/png")})
    assert r.status_code == 200 and r.json()["status"] == "confident" and r.json()["top"][0]["class_name"] == "a"


@pytest.mark.parametrize("payload", [b"", b"not an image", b"GIF89a" + b"0" * 50, b"x" * (8 * 1024 * 1024 + 1)])
def test_bad_uploads_get_422_envelope(make, payload):
    r = make().post("/api/diagnose", files={"file": ("l.png", payload, "image/png")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"


def test_serverless_mode(make, leaf):
    c = make(serverless=True)
    assert c.get("/api/health").json()["server_inference"] is False
    assert c.post("/api/diagnose", files={"file": ("l.png", png(leaf), "image/png")}).status_code == 501
    assert c.get("/api/history").status_code == 501


@pytest.mark.parametrize("body,status", [
    ({"class_name": "Tomato___Late_blight", "confidence": 0.99}, 200),
    ({"class_name": "Nope", "confidence": 0.99}, 404),
    ({"class_name": "Tomato___Late_blight", "confidence": 1.5}, 422),
    ({"class_name": "Tomato___Late_blight", "confidence": "NaN"}, 422),
    ({"class_name": "Tomato___Late_blight", "confidence": 0.9, "question": "x" * 301}, 422),
    ({"class_name": "Tomato___Late_blight", "confidence": 0.9, "role": "admin"}, 422),
])
def test_explain_status_codes(make, body, status):
    assert make().post("/api/explain", json=body).status_code == status


def test_rate_limit(make):
    c = make(per_minute=2)
    body = {"class_name": "Tomato___Late_blight", "confidence": 0.99}
    assert [c.post("/api/explain", json=body).status_code for _ in range(3)] == [200, 200, 429]


def test_history_is_idempotent_capped_and_clearable(make):
    c = make()
    item = lambda i: {"id": f"id-{i:08d}", "created_at": f"2026-01-0{i}", "class_name": "a", "confidence": 0.5,
                      "status": "abstain", "mode": "local"}
    for i in (1, 1, 2, 3, 4):
        assert c.post("/api/history", json=item(i)).status_code == 201
    assert [r["id"] for r in c.get("/api/history").json()] == ["id-00000004", "id-00000003", "id-00000002"]
    assert c.delete("/api/history").status_code == 204 and c.get("/api/history").json() == []


def test_cors_allows_only_listed_origins(make):
    c = make()
    assert "access-control-allow-origin" not in c.get("/api/health", headers={"Origin": "https://evil.test"}).headers
    assert c.get("/api/health", headers={"Origin": "http://localhost:5173"}).headers["access-control-allow-origin"]


def test_errors_do_not_leak_internals(make, monkeypatch):
    c = make()
    monkeypatch.setattr(deps, "history", lambda: (_ for _ in ()).throw(RuntimeError("/secret/path")))
    r = c.get("/api/history")
    assert r.status_code == 500 and "secret" not in r.text
