"""
Integration tests for InferHub. Uses FastAPI's TestClient (in-process, no
real network) plus real subprocess model-server deployments, so these tests
exercise the same code paths as production traffic.

Run with: pytest -v
"""
import os
import io
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["DATABASE_URL"] = "sqlite:///./test_inferhub.db"
os.environ["INFERHUB_MODEL_STORAGE"] = "./test_model_storage"

from app.main import app  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def auth_headers():
    client.post("/auth/register", json={"email": "test@inferhub.dev", "password": "testpass123"})
    resp = client.post("/auth/login", data={"email": "test@inferhub.dev", "password": "testpass123"})
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def model_file():
    from sklearn.linear_model import LogisticRegression
    X = np.random.rand(100, 4)
    y = (X[:, 0] > 0.5).astype(int)
    model = LogisticRegression().fit(X, y)
    buf = io.BytesIO()
    joblib.dump(model, buf)
    buf.seek(0)
    return buf


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_register_and_login(auth_headers):
    me = client.get("/auth/me", headers=auth_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "test@inferhub.dev"


def test_upload_model(auth_headers, model_file):
    resp = client.post(
        "/models/upload",
        headers=auth_headers,
        data={"name": "TestModel", "framework": "sklearn", "accuracy": "0.9"},
        files={"file": ("model.joblib", model_file, "application/octet-stream")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == 1
    assert body["file_hash"]


def test_deploy_and_predict(auth_headers, model_file):
    upload = client.post(
        "/models/upload",
        headers=auth_headers,
        data={"name": "DeployTest", "framework": "sklearn"},
        files={"file": ("model.joblib", model_file, "application/octet-stream")},
    )
    version_id = upload.json()["id"]

    deploy = client.post(
        "/deployments",
        headers=auth_headers,
        json={"model_version_id": version_id, "min_replicas": 1, "max_replicas": 2},
    )
    assert deploy.status_code == 200
    dep = deploy.json()
    assert dep["status"] == "running"

    try:
        pred = client.post(
            f"/predict/{dep['id']}",
            headers=auth_headers,
            json={"features": [0.1, 0.2, 0.3, 0.4]},
        )
        assert pred.status_code == 200
        assert "prediction" in pred.json()

        gpu = client.get("/gpu/status", headers=auth_headers)
        assert gpu.status_code == 200
        assert any(g["assigned_deployment_id"] == dep["id"] for g in gpu.json()["gpus"])

        metrics = client.get("/metrics")
        assert b"inferhub_inference_requests_total" in metrics.content
    finally:
        client.post(f"/deployments/{dep['id']}/stop", headers=auth_headers)


def test_model_quota(auth_headers, model_file):
    client.post("/auth/register", json={"email": "quota@inferhub.dev", "password": "testpass123"})
    login = client.post("/auth/login", data={"email": "quota@inferhub.dev", "password": "testpass123"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    for i in range(10):
        model_file.seek(0)
        r = client.post(
            "/models/upload", headers=headers,
            data={"name": f"QuotaModel{i}", "framework": "sklearn"},
            files={"file": ("m.joblib", model_file, "application/octet-stream")},
        )
        assert r.status_code == 200

    model_file.seek(0)
    r = client.post(
        "/models/upload", headers=headers,
        data={"name": "OneTooMany", "framework": "sklearn"},
        files={"file": ("m.joblib", model_file, "application/octet-stream")},
    )
    assert r.status_code == 403


def test_gpu_scheduling_algorithms(auth_headers):
    from app.gpu_scheduler import ALGORITHMS
    resp = client.get("/gpu/benchmark?num_requests=6&memory_mb=4096", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == set(ALGORITHMS)
    for algo_result in body.values():
        assert algo_result["assigned"] + algo_result["queued"] == 6


def test_blue_green_promote_and_shadow(auth_headers, model_file):
    def upload(name):
        model_file.seek(0)
        r = client.post(
            "/models/upload", headers=auth_headers,
            data={"name": name, "framework": "sklearn"},
            files={"file": ("m.joblib", model_file, "application/octet-stream")},
        )
        return r.json()["id"]

    v1 = upload("BGShadowTest")
    v2 = upload("BGShadowTest")

    blue = client.post("/deployments", headers=auth_headers,
                        json={"model_version_id": v1, "min_replicas": 1, "max_replicas": 1}).json()
    green = client.post("/deployments", headers=auth_headers, json={
        "model_version_id": v2, "min_replicas": 1, "max_replicas": 1,
        "strategy": "blue_green", "parent_deployment_id": blue["id"],
    }).json()
    assert green["traffic_weight"] == 0  # blue-green starts dark

    try:
        promote = client.post(f"/deployments/{green['id']}/promote", headers=auth_headers)
        assert promote.status_code == 200
        assert promote.json()["traffic_weight"] == 100

        deps = {d["id"]: d for d in client.get("/deployments", headers=auth_headers).json()}
        assert deps[blue["id"]]["status"] == "stopped"  # parent stopped on promotion
        assert deps[green["id"]]["status"] == "running"
    finally:
        client.post(f"/deployments/{green['id']}/stop", headers=auth_headers)

    # shadow: primary serves the response, shadow silently mirrors and never gets weight
    v3 = upload("ShadowSuite")
    primary = client.post("/deployments", headers=auth_headers,
                           json={"model_version_id": v1, "min_replicas": 1, "max_replicas": 1}).json()
    shadow = client.post("/deployments", headers=auth_headers, json={
        "model_version_id": v3, "min_replicas": 1, "max_replicas": 1,
        "strategy": "shadow", "parent_deployment_id": primary["id"],
    }).json()
    assert shadow["traffic_weight"] == 0

    try:
        pred = client.post(f"/predict/{primary['id']}", headers=auth_headers,
                            json={"features": [0.1, 0.2, 0.3, 0.4]})
        assert pred.status_code == 200

        metrics_text = client.get("/metrics").text
        assert f'deployment_id="{shadow["id"]}"' in metrics_text  # shadow's latency was recorded
    finally:
        client.post(f"/deployments/{primary['id']}/stop", headers=auth_headers)
        client.post(f"/deployments/{shadow['id']}/stop", headers=auth_headers)


def test_autoscaler_recommendation(auth_headers, model_file):
    model_file.seek(0)
    upload = client.post(
        "/models/upload", headers=auth_headers,
        data={"name": "AutoscaleTest", "framework": "sklearn"},
        files={"file": ("m.joblib", model_file, "application/octet-stream")},
    )
    version_id = upload.json()["id"]
    dep = client.post("/deployments", headers=auth_headers, json={
        "model_version_id": version_id, "min_replicas": 1, "max_replicas": 3,
    }).json()

    try:
        for _ in range(5):
            client.post(f"/predict/{dep['id']}", headers=auth_headers,
                        json={"features": [0.1, 0.2, 0.3, 0.4]})

        rec = client.get(f"/deployments/{dep['id']}/autoscale", headers=auth_headers)
        assert rec.status_code == 200
        body = rec.json()
        assert body["latency"]["samples"] == 5
        assert "recommended_replicas" in body
    finally:
        client.post(f"/deployments/{dep['id']}/stop", headers=auth_headers)


def test_api_key_auth_on_predict(auth_headers, model_file):
    me = client.get("/auth/me", headers=auth_headers).json()
    api_key = me["api_key"]

    model_file.seek(0)
    upload = client.post(
        "/models/upload", headers=auth_headers,
        data={"name": "ApiKeyTest", "framework": "sklearn"},
        files={"file": ("m.joblib", model_file, "application/octet-stream")},
    )
    version_id = upload.json()["id"]
    dep = client.post("/deployments", headers=auth_headers,
                       json={"model_version_id": version_id, "min_replicas": 1, "max_replicas": 1}).json()

    try:
        resp = client.post(f"/predict/{dep['id']}", headers={"X-API-Key": api_key},
                            json={"features": [0.1, 0.2, 0.3, 0.4]})
        assert resp.status_code == 200
    finally:
        client.post(f"/deployments/{dep['id']}/stop", headers=auth_headers)
