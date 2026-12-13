"""ЛР7: FastAPI/joblib, пороги дрейфа, негативные контроли и Evidently."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import lab5
import lab6
import lab7


@pytest.fixture(scope="module")
def source_registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab7_reg")
    lab6.prepare(out=root, force=True)
    return root / "registry.json"


@pytest.fixture
def client(source_registry, tmp_path):
    # Копируем реестр и две модели: тесты не изменяют результаты ЛР6.
    import shutil

    local = tmp_path / "registry.json"
    shutil.copyfile(source_registry, local)
    (tmp_path / "models").mkdir()
    for name in ("model_v1.joblib", "model_v2.joblib"):
        shutil.copyfile(source_registry.parent / "models" / name, tmp_path / "models" / name)
    api = lab7.extend_app(lab6.create_app(local))
    with TestClient(api) as session:
        yield session


@pytest.fixture(scope="module")
def valid_row():
    return lab6.get_real_features()


def test_configuration_schema_and_worker_cap():
    config = lab7.load_config()
    assert config.variant == 25
    assert config.window_step <= config.window_size
    assert 1 <= lab7.worker_cap(config) <= lab7.logical_cpus()
    for changes in (
        {"window_step": config.window_size + 1},
        {"max_workers": 0},
        {"unrecognized": 3},
    ):
        with pytest.raises(ValidationError):
            lab7.Config.model_validate({**config.model_dump(), **changes})


def test_batch_contract_1_and_multiple_workers(client, valid_row):
    client.app.state.service.state["canary"] = None  # сравниваем один и тот же маршрут версии
    samples = [{"features": valid_row} for _ in range(72)]
    one = client.post("/predict/batch", json={"samples": samples, "workers": 1})
    assert one.status_code == 200, one.text
    assert len(one.json()["results"]) == len(samples)
    assert one.json()["fallback_used"] is False
    assert all(0 <= p["probability_malignant"] <= 1 for p in one.json()["results"])
    multiple = min(2, lab7.worker_cap())
    parallel = client.post("/predict/batch", json={"samples": samples, "workers": multiple})
    assert parallel.status_code == 200, parallel.text
    p1 = [p["probability_malignant"] for p in one.json()["results"]]
    p2 = [p["probability_malignant"] for p in parallel.json()["results"]]
    assert p1 == pytest.approx(p2, abs=1e-12)
    assert parallel.json()["workers_used"] == multiple


def test_batch_same_probabilities_as_single_predict(client, valid_row):
    single = client.post("/predict", json={"features": valid_row})
    batch = client.post("/predict/batch", json={"samples": [{"features": valid_row}]})
    assert single.status_code == 200
    assert batch.status_code == 200
    assert batch.json()["results"][0]["probability_malignant"] == pytest.approx(
        single.json()["probability_malignant"]
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"workers": 1},
        {"samples": "wrong", "workers": 1},
        {"samples": []},
        {"samples": [{"features": [1.0] * 29}]},
        {"samples": [{"features": ["Infinity"] * 30}]},
        {"samples": [{"features": [1e30] * 30}]},
        {"samples": [{"features": [1.0] * 30}], "workers": 0},
        {"samples": [{"features": [1.0] * 30}], "workers": 65},
    ],
)
def test_negative_input_gets_422(client, payload):
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422
    assert response.json().get("detail")


def test_workers_above_cpu_and_config_rejected(client, valid_row):
    response = client.post(
        "/predict/batch",
        json={"samples": [{"features": valid_row}], "workers": lab7.worker_cap() + 1},
    )
    assert response.status_code == 422
    assert "maximum_available" in str(response.json())


def test_worker_exception_falls_back_and_preserves_every_row(source_registry, valid_row):
    service = lab6.ModelService(source_registry)
    assignments = []
    for i in range(70):
        version, model = service.route(np.asarray(valid_row))
        assignments.append((i, version, model, np.asarray(valid_row)))

    def fail(_chunk):
        raise RuntimeError("Injected worker failure")

    predictions, fallback = lab7.parallel_predict(
        assignments, min(2, lab7.worker_cap()), runner=fail
    )
    assert fallback
    assert len(predictions) == 70
    assert all(prediction.version in ("v1", "v2") for prediction in predictions)


def test_concurrent_requests_and_health_survive(client, valid_row):
    payload = {"samples": [{"features": valid_row}] * 40, "workers": 1}

    def call(_):
        return client.post("/predict/batch", json=payload)

    with ThreadPoolExecutor(max_workers=4) as executor:
        responses = list(executor.map(call, range(16)))
    assert len(responses) == 16
    assert all(r.status_code == 200 and len(r.json()["results"]) == 40 for r in responses)
    assert client.get("/health").status_code == 200


def test_app_includes_existing_lab6_routes(client):
    for path in ("/health", "/models", "/metrics", "/openapi.json"):
        assert client.get(path).status_code == 200
    assert "/predict/batch" in client.get("/openapi.json").json()["paths"]


def test_benchmark_repeats_and_warmup(client):
    config = lab7.load_config().model_copy(
        update={"batch_size": 32, "warmup_repeats": 1, "benchmark_repeats": 3}
    )
    real = lab5.real_data(lab5.load_config())
    data = lab7.synthetic_frame(config, real, seed=101, n_rows=100)
    rows = lab7.benchmark(client, data, config)
    workers = {r["workers"] for r in rows}
    assert 1 in workers
    for w in workers:
        assert len([r for r in rows if r["workers"] == w and r["phase"] == "measure"]) == 3
        assert len([r for r in rows if r["workers"] == w and r["phase"] == "warmup"]) == 1
    assert all(row["elapsed_ms"] > 0 and row["request_ok"] for row in rows)


def test_monitor_clean_drift_mean_and_class_detection():
    cfg = lab7.load_config()
    real = lab5.real_data(lab5.load_config())
    reference = lab7.synthetic_frame(cfg, real, cfg.seed, cfg.reference_rows)
    clean = lab7.synthetic_frame(cfg, real, cfg.seed + 11, cfg.clean_rows)
    mean = lab7.synthetic_frame(cfg, real, cfg.seed + 21, cfg.drift_rows, shift=cfg.mean_shift_std)
    share = lab7.synthetic_frame(
        cfg, real, cfg.seed + 31, cfg.drift_rows, share=cfg.malignant_share
    )
    # Прогнозы действительно от обученного объекта модели ЛР6, метки не используются.
    model = __import__("joblib").load(lab6.OUT / "models/model_v1.joblib")
    for frame in (reference, clean, mean, share):
        frame["probability_malignant"] = model.predict_proba(
            frame[lab5.FEATURES].to_numpy(dtype=float)
        )[:, 1]
    for scenario, stream, injection in (
        ("clean", clean, None),
        ("mean_shift", __import__("pandas").concat([clean, mean], ignore_index=True), len(clean)),
        ("class_share", __import__("pandas").concat([clean, share], ignore_index=True), len(clean)),
    ):
        metrics = lab7.window_drift(reference, stream, scenario, injection, cfg)
        verdict = lab7.assess_drift(metrics, scenario, injection, cfg)
        assert verdict["false_alarms"] == 0
        assert verdict["delay_samples"] <= cfg.deadline_samples
        assert len(metrics) > 0


def test_bad_drift_threshold_causes_false_alarm_failure():
    config = lab7.load_config()
    fake = [{"alert": 1, "window_end": config.window_size}]
    with pytest.raises(AssertionError, match="False alarms"):
        lab7.assess_drift(fake, "clean", None, config)


def test_missed_or_late_drift_fails():
    cfg = lab7.load_config()
    with pytest.raises(AssertionError, match="not detected"):
        lab7.assess_drift(
            [{"alert": 0, "window_end": cfg.clean_rows + cfg.window_size}],
            "mean_shift",
            cfg.clean_rows,
            cfg,
        )
    late = [{"alert": 1, "window_end": cfg.clean_rows + cfg.deadline_samples + cfg.window_step}]
    with pytest.raises(AssertionError, match="Late"):
        lab7.assess_drift(late, "mean_shift", cfg.clean_rows, cfg)


def test_evidently_real_report_if_installed(tmp_path):
    pytest.importorskip("evidently")
    cfg = lab7.load_config()
    real = lab5.real_data(lab5.load_config())
    reference = lab7.synthetic_frame(cfg, real, 42, 512)
    drifted = lab7.synthetic_frame(cfg, real, 43, 512, shift=1.5)
    for frame in (reference, drifted):
        frame["probability_malignant"] = frame[lab5.FEATURES[0]] / 100
    result = lab7.evidently_report(reference, drifted, tmp_path / "evidently.html")
    assert result["library"] == "evidently"
    assert len(result["html_sha256"]) == 64
    assert (tmp_path / "evidently.html").stat().st_size > 100


def test_evidence_json_path_is_relative():
    cfg = lab7.load_config()
    assert cfg.variant == 25
    assert not str(lab7.EVIDENTLY_DIR).startswith("http://")
    assert len(lab5.FEATURES) == 30
