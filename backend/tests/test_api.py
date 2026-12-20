from fastapi.testclient import TestClient

from app.main import app


def test_health_and_request_id():
    r = TestClient(app).get("/api/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"} and "x-request-id" in r.headers
