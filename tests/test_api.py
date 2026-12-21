import pytest
from fastapi.testclient import TestClient

from fraud.api import create_app
from fraud.config import Settings
from fraud.data import V_COLS


def tx(**over):
    return {"transaction_id": "t1", "Time": 100.0, "Amount": 12.5,
            **{v: 0.0 for v in V_COLS}, **over}


@pytest.fixture
def client(trained_bundle):
    with TestClient(create_app(Settings(max_batch=5), bundle=trained_bundle)) as c:
        yield c


def test_health_and_ready(client, trained_bundle):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["model_version"] == trained_bundle.version


def test_predict(client, trained_bundle):
    r = client.post("/v1/predict", json={"transactions": [tx(), tx(transaction_id="t2", V1=-6,
                                                                   V4=5, V14=-7)]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == trained_bundle.version
    p = body["predictions"]
    assert [x["transaction_id"] for x in p] == ["t1", "t2"]
    assert p[1]["fraud_probability"] > p[0]["fraud_probability"]
    assert "X-Request-ID" in r.headers


@pytest.mark.parametrize("payload", [
    {"transactions": []},
    {"transactions": [tx(Amount=-1)]},
    {"transactions": [tx(V3=None)]},
    {"transactions": [tx(unknown_field=1)]},
    {"transactions": [{k: v for k, v in tx().items() if k != "V7"}]},
])
def test_predict_validation(client, payload):
    assert client.post("/v1/predict", json=payload).status_code == 422


def test_time_required_when_model_uses_it(client):
    assert client.post("/v1/predict", json={"transactions": [tx(Time=None)]}).status_code == 422


def test_batch_limit(client):
    assert client.post("/v1/predict", json={"transactions": [tx()] * 6}).status_code == 413


def test_api_key(trained_bundle):
    app = create_app(Settings(api_key="s3cret"), bundle=trained_bundle)
    with TestClient(app) as c:
        assert c.post("/v1/predict", json={"transactions": [tx()]}).status_code == 401
        assert c.post("/v1/predict", json={"transactions": [tx()]},
                      headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200  # probes stay open


def test_not_ready_without_model(tmp_path):
    with TestClient(create_app(Settings(model_dir=tmp_path))) as c:
        assert c.get("/ready").status_code == 503
        assert c.post("/v1/predict", json={"transactions": [tx()]}).status_code == 503
