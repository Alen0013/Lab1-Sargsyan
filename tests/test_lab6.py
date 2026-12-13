"""Проверки ЛР6: контракты, версии, переключение без простоя и мониторинг."""

import json
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import lab6
import lab6_monitor


@pytest.fixture(scope="module")
def source_registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab6_models")
    # Only the test fixture is generated; real report is produced by `lab6.py run`.
    lab6.prepare(out=root, force=True)
    return root / "registry.json"


@pytest.fixture
def isolated_registry(source_registry, tmp_path):
    source = source_registry.parent
    (tmp_path / "models").mkdir()
    for path in (source / "models").glob("*.joblib"):
        (tmp_path / "models" / path.name).write_bytes(path.read_bytes())
    (tmp_path / "registry.json").write_bytes(source_registry.read_bytes())
    return tmp_path / "registry.json"


@pytest.mark.parametrize(
    "invalid",
    [{"variant": 24}, {"canary_share": -1}, {"seed": -1}, {"requests_per_endpoint": 2}],
)
def test_invalid_config_rejected(invalid):
    cfg = lab6.load_config()
    with pytest.raises(ValidationError):
        lab6.Config.model_validate(cfg.model_dump() | invalid)


def test_two_models_are_real_and_distinct(source_registry):
    state = json.loads(source_registry.read_text(encoding="utf-8"))
    assert state["active"] == "v1"
    assert state["versions"]["v2"]["status"] == "canary"
    v1, v2 = (state["versions"][v] for v in ("v1", "v2"))
    assert v1["sha256"] != v2["sha256"]
    for meta in (v1, v2):
        file = source_registry.parent / meta["path"]
        assert lab6.sha256(file) == meta["sha256"]
        prediction = joblib.load(file).predict_proba(np.array([lab6.get_real_features()]))
        assert prediction.shape == (1, 2)
        assert 0 < meta["metrics"]["brier"] < 0.25


def test_registry_has_version_lifecycle(source_registry):
    state = json.loads(source_registry.read_text(encoding="utf-8"))
    statuses = {row["status"] for row in state["history"]}
    assert {"preparing", "ready", "canary", "working"} <= statuses
    assert state["source_sha256"] == lab6.SOURCE_HASH


def test_api_contracts_reject_bad_inputs(isolated_registry):
    with TestClient(lab6.create_app(isolated_registry)) as client:
        features = lab6.get_real_features()
        for path in ("/health", "/models", "/metrics"):
            assert client.get(path).status_code == 200
        response = client.post("/predict", json={"features": features})
        assert response.status_code == 200
        assert 0 <= response.json()["probability_malignant"] <= 1
        for body in (
            {},
            {"features": "wrong"},
            {"features": features[:-1]},
            {"features": [1e9] + features[1:]},
        ):
            answer = client.post("/predict", json=body)
            assert answer.status_code == 422, answer.text
        assert client.get("/metrics").json()["validation_rejections"] == 4


def test_canary_routes_small_share(isolated_registry):
    with TestClient(lab6.create_app(isolated_registry)) as client:
        versions = [
            client.post("/predict", json={"features": lab6.get_real_features()}).json()["version"]
            for _ in range(30)
        ]
        assert versions.count("v2") == 3
        assert versions.count("v1") == 27


def test_promote_and_rollback_remain_available(isolated_registry):
    with TestClient(lab6.create_app(isolated_registry)) as client:
        features = {"features": lab6.get_real_features()}
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _i: client.post("/predict", json=features), range(30)))
        assert all(r.status_code == 200 for r in results)
        p = client.post("/promote", json={"version": "v2"})
        assert p.status_code == 200
        assert client.get("/health").json()["active"] == "v2"
        assert client.post("/predict", json=features).json()["version"] == "v2"
        r = client.post("/rollback")
        assert r.status_code == 200
        assert client.get("/health").json()["active"] == "v1"
        data = client.get("/models").json()
        assert data["versions"]["v1"]["status"] == "working"
        assert data["versions"]["v2"]["status"] == "retired"
        assert any(row["action"] == "rollback" for row in data["history"])


def test_corrupt_candidate_blocked_and_no_downtime(isolated_registry):
    trial = lab6.ModelService(isolated_registry)
    file = trial.model_file("v2")
    with file.open("ab") as target:
        target.write(b"tampered")
    with pytest.raises(HTTPException) as error:
        trial.promote("v2")
    assert error.value.status_code == 409
    assert trial.state["active"] == "v1"
    name, model = trial.route(lab6.get_real_features())
    assert name == "v1"
    assert np.isfinite(model.predict_proba([lab6.get_real_features()])).all()


def test_monitor_records_real_plot(tmp_path, monkeypatch):
    monkeypatch.setattr(lab6_monitor, "OUT", tmp_path)
    monkeypatch.setattr(lab6_monitor, "HISTORY", tmp_path / "monitor_history.jsonl")
    monkeypatch.setattr(lab6_monitor, "LOG", tmp_path / "monitoring.log")
    monkeypatch.setattr(lab6_monitor, "PLOT", tmp_path / "monitoring.png")
    lab6_monitor.record_snapshot(
        {
            "time": "2026-12-06T00:00:00Z",
            "service": "ok",
            "active": "v1",
            "successful": 100,
            "unexpected_failures": 0,
        }
    )
    lab6_monitor.record_snapshot(
        {
            "time": "2026-12-06T00:00:01Z",
            "service": "ok",
            "active": "v2",
            "successful": 300,
            "unexpected_failures": 0,
        }
    )
    with TestClient(lab6_monitor.app) as client:
        assert client.get("/state").json()["latest"]["active"] == "v2"
        assert client.get("/plot.png").status_code == 200
        assert client.get("/plot.png").headers["content-type"] == "image/png"
    assert lab6_monitor.LOG.read_text(encoding="utf-8").count("service=ok") == 2


def test_load_from_registry_after_restart(isolated_registry):
    original = lab6.ModelService(isolated_registry)
    original.promote("v2")
    restarted = lab6.ModelService(isolated_registry)
    assert restarted.status()["active"] == "v2"
    assert restarted.rollback()["active"] == "v1"


def test_no_unvalidated_model_filename(isolated_registry):
    with TestClient(lab6.create_app(isolated_registry)) as client:
        reply = client.post("/promote", json={"version": "arbitrary-file.joblib"})
        assert reply.status_code == 404
        assert client.get("/health").json()["active"] == "v1"


def test_monitor_missing_data_reports_404(tmp_path, monkeypatch):
    monkeypatch.setattr(lab6_monitor, "HISTORY", tmp_path / "none.jsonl")
    monkeypatch.setattr(lab6_monitor, "PLOT", tmp_path / "none.png")
    with TestClient(lab6_monitor.app) as client:
        assert client.get("/state").status_code == 404
        assert client.get("/plot.png").status_code == 404
