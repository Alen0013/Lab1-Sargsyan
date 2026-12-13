"""ЛР6 (вариант 25): FastAPI, две версии ML-модели, promotion/rollback и проверки."""

import argparse
import csv
import hashlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import joblib
import numpy as np
import yaml
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

import lab2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB6"
REGISTRY = OUT / "registry.json"
SOURCE_HASH = "fed3eb72d0575ef6192293f5093c6e801b1476b577d0386bf4455504522172ed"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head():
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unversioned"


class Config(BaseModel):
    """Вся конфигурация ЛР6 проверяется Pydantic."""

    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    data_path: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    candidate_epochs: int = Field(ge=2, le=30)
    candidate_alpha: float = Field(gt=0, lt=1)
    canary_share: float = Field(gt=0, lt=0.5)
    range_margin: float = Field(gt=0.0, le=2.0)
    seed: int = Field(ge=0)
    requests_per_endpoint: int = Field(ge=100, le=1000)


def load_config():
    content = yaml.safe_load((ROOT / "configs/lab6.yaml").read_text(encoding="utf-8"))
    return Config.model_validate(content)


class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=30, max_length=30)

    @field_validator("features")
    @classmethod
    def numbers_finite(cls, values):
        if not all(np.isfinite(value) for value in values):
            raise ValueError("All features must be finite numbers")
        return values


class PredictResponse(BaseModel):
    version: str
    prediction: int
    probability_malignant: float
    confidence: float


class VersionRequest(BaseModel):
    version: str | None = None


def test_quality(model, config):
    """Независимая test-часть ЛР2: только оценка, без обучения."""
    reader = lab2.Reader("chunks", config)
    brier_sum = correct = count = 0
    for x, y, split in reader.rows():
        mask = split == "test"
        if mask.any():
            p = model.predict_proba(x[mask])[:, 1]
            brier_sum += float(np.sum((p - y[mask]) ** 2))
            correct += int(np.sum((p >= 0.5) == y[mask]))
            count += int(mask.sum())
    if count == 0:
        raise ValueError("Test split is empty")
    return {"brier": brier_sum / count, "accuracy": correct / count, "test_n": count}


def train_bounds(config, margin):
    """Границы допустимых входов только по train, с объявленным запасом."""
    minima = np.full(30, np.inf)
    maxima = np.full(30, -np.inf)
    for x, _, split in lab2.Reader("chunks", config).rows():
        train = x[split == "train"]
        if len(train):
            minima = np.minimum(minima, train.min(axis=0))
            maxima = np.maximum(maxima, train.max(axis=0))
    span = maxima - minima
    if not np.all(np.isfinite(span)) or not np.all(span > 0):
        raise ValueError("Invalid training feature ranges")
    return (minima - margin * span).tolist(), (maxima + margin * span).tolist()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(out=OUT, force=False):
    """Две настоящие версии: готовый ML ЛР2 и переобученный кандидат."""
    out = Path(out)
    registry_path = out / "registry.json"
    if registry_path.exists() and not force:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        for name, metadata in data["versions"].items():
            file = out / metadata["path"]
            if sha256(file) != metadata["sha256"]:
                raise ValueError(f"Model {name} has a different SHA256")
        return data

    settings = load_config()
    if sha256(ROOT / settings.data_path) != SOURCE_HASH:
        raise ValueError("Source dataset SHA256 mismatch")
    source = ROOT / settings.base_model
    if not source.exists():
        raise FileNotFoundError(f"No Lab2 model: {source}. Run Lab2 first.")
    folder = out / "models"
    folder.mkdir(parents=True, exist_ok=True)
    v1_file = folder / "model_v1.joblib"
    v2_file = folder / "model_v2.joblib"
    shutil.copyfile(source, v1_file)
    v1 = joblib.load(v1_file)
    alt = lab2.load_config().model_copy(
        update={"epochs": settings.candidate_epochs, "alpha": settings.candidate_alpha}
    )
    reader, _raw_model, v2, _prevalence, _counts = lab2.train("full", alt)
    del reader
    joblib.dump(v2, v2_file)
    hash_v1 = sha256(v1_file)
    hash_v2 = sha256(v2_file)
    if hash_v1 == hash_v2:
        raise AssertionError("Candidate must have genuinely different model weights")
    low, high = train_bounds(lab2.load_config(), settings.range_margin)
    registry = {
        "author": settings.author,
        "variant": 25,
        "code_commit": git_head(),
        "source_sha256": SOURCE_HASH,
        "active": "v1",
        "previous": None,
        "canary": "v2",
        "canary_share": settings.canary_share,
        "feature_min": low,
        "feature_max": high,
        "versions": {
            "v1": {
                "path": "models/model_v1.joblib",
                "sha256": hash_v1,
                "status": "working",
                "metrics": test_quality(v1, lab2.load_config()),
                "training": "Published calibrated classifier from Lab2",
            },
            "v2": {
                "path": "models/model_v2.joblib",
                "sha256": hash_v2,
                "status": "canary",
                "metrics": test_quality(v2, lab2.load_config()),
                "training": f"Lab2 SGD logistic epochs={settings.candidate_epochs}, alpha={settings.candidate_alpha}",
            },
        },
        "history": [
            {"time": now(), "action": "prepare", "version": "v2", "status": "preparing"},
            {"time": now(), "action": "ready", "version": "v2", "status": "ready"},
            {"time": now(), "action": "canary", "version": "v2", "status": "canary"},
            {"time": now(), "action": "activate", "version": "v1", "status": "working"},
        ],
    }
    write_json(registry_path, registry)
    return registry


class ModelService:
    """Указатель активной модели меняется под lock; текущие запросы не прерываются."""

    def __init__(self, path=REGISTRY):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text(encoding="utf-8"))
        self.models = {}
        for name in self.state["versions"]:
            self.models[name] = self.load_version(name)
        self.lock = threading.RLock()
        self.ticket = 0
        self.requests = 0
        self.ok_requests = 0
        self.validation_rejections = 0
        self.fail_requests = 0
        self.per_version = Counter()
        self.latencies = []

    def model_file(self, name):
        return self.path.parent / self.state["versions"][name]["path"]

    def load_version(self, name):
        if name not in self.state["versions"]:
            raise HTTPException(404, detail=f"Unknown model version: {name}")
        meta = self.state["versions"][name]
        if sha256(self.model_file(name)) != meta["sha256"]:
            raise HTTPException(409, detail=f"Model {name} SHA256 mismatch: load refused")
        return joblib.load(self.model_file(name))

    def route(self, vector):
        with self.lock:
            self.ticket += 1
            name = self.state["active"]
            canary = self.state.get("canary")
            share = self.state.get("canary_share", 0.0)
            period = max(1, round(1 / share)) if share else 0
            if canary and period and (self.ticket % period == 0):
                name = canary  # deterministic configured canary fraction
            self.per_version[name] += 1
            model = self.models[name]
        return name, model

    def status(self):
        with self.lock:
            return json.loads(json.dumps(self.state))

    def stats(self):
        with self.lock:
            return {
                "requests": self.requests,
                "successful": self.ok_requests,
                "validation_rejections": self.validation_rejections,
                "unexpected_failures": self.fail_requests,
                "by_version": dict(self.per_version),
                "active": self.state["active"],
                "canary": self.state.get("canary"),
                "p50_ms": float(np.percentile(self.latencies, 50)) if self.latencies else 0.0,
                "p95_ms": float(np.percentile(self.latencies, 95)) if self.latencies else 0.0,
            }

    def record(self, status_code, elapsed):
        with self.lock:
            self.requests += 1
            if status_code == 422:
                self.validation_rejections += 1
            elif status_code < 400:
                self.ok_requests += 1
            else:
                self.fail_requests += 1
            if len(self.latencies) < 10000:
                self.latencies.append(elapsed)

    def switch(self, target, action):
        with self.lock:
            old = self.state["active"]
            if target == old:
                raise HTTPException(409, detail="Requested version is already working")
            # Always check integrity just BEFORE switching; never trust a stale cached blob.
            loaded = self.load_version(target)
            self.models[target] = loaded
            self.state["versions"][old]["status"] = "retired"
            self.state["versions"][target]["status"] = "working"
            self.state["active"] = target
            self.state["previous"] = old
            self.state["canary"] = None
            self.state["history"].append(
                {
                    "time": now(),
                    "action": action,
                    "from": old,
                    "to": target,
                    "explanation": "Verified SHA256 and atomic pointer switch",
                }
            )
            write_json(self.path, self.state)
            return {"status": "PASS", "action": action, "from": old, "active": target}

    def promote(self, target="v2"):
        return self.switch(target, "promote")

    def rollback(self):
        old = self.state.get("previous")
        if old is None:
            raise HTTPException(409, detail="No previous working version")
        return self.switch(old, "rollback")


@asynccontextmanager
async def lifespan(app):
    app.state.service = ModelService(app.state.registry_path)
    yield


def create_app(registry_path=REGISTRY):
    app = FastAPI(title="LAB6 calibrated breast-cancer model", lifespan=lifespan)
    app.state.registry_path = registry_path

    def current_service(request: Request):
        return request.app.state.service

    @app.middleware("http")
    async def record_requests(request, call_next):
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            if hasattr(request.app.state, "service"):
                request.app.state.service.record(500, (time.perf_counter() - start) * 1000)
            raise
        if hasattr(request.app.state, "service"):
            request.app.state.service.record(
                response.status_code, (time.perf_counter() - start) * 1000
            )
        return response

    @app.get("/health")
    def health(service=Depends(current_service)):
        return {"status": "ok", "active": service.state["active"], "variant": 25}

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, service=Depends(current_service)):
        values = np.asarray(payload.features, dtype=np.float64)
        mins, maxs = (
            np.asarray(service.state["feature_min"]),
            np.asarray(service.state["feature_max"]),
        )
        invalid = np.where((values < mins) | (values > maxs))[0]
        if len(invalid):
            raise HTTPException(
                422,
                detail={"field": f"features[{invalid[0]}]", "reason": "out_of_training_range"},
            )
        version, model = service.route(values)
        p = float(model.predict_proba(values.reshape(1, -1))[0, 1])
        return PredictResponse(
            version=version,
            prediction=int(p >= 0.5),
            probability_malignant=p,
            confidence=max(p, 1 - p),
        )

    @app.get("/metrics")
    def metrics(service=Depends(current_service)):
        return service.stats()

    @app.get("/models")
    def models(service=Depends(current_service)):
        return service.status()

    @app.post("/promote")
    def promote(
        body: VersionRequest = Body(default=VersionRequest()), service=Depends(current_service)
    ):
        return service.promote(body.version or "v2")

    @app.post("/rollback")
    def rollback(service=Depends(current_service)):
        return service.rollback()

    return app


app = create_app()


def find_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def await_server(url, attempts=60):
    with httpx.Client(timeout=1, trust_env=False) as client:
        for _ in range(attempts):
            try:
                if client.get(url + "/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
    raise RuntimeError(f"Server did not start: {url}")


def get_real_features():
    settings = load_config()
    path = ROOT / settings.data_path
    with path.open(encoding="utf-8") as file:
        next(file)  # scikit-learn CSV contains its first line with dimensions
        first = next(file)
    return [float(v) for v in next(csv.reader([first]))[:-1]]


def negative_hash_control():
    """Corrupt a temporary candidate, refuse switch, and keep original working."""
    with tempfile.TemporaryDirectory() as temp_dir:
        dest = Path(temp_dir)
        source = json.loads(REGISTRY.read_text(encoding="utf-8"))
        (dest / "models").mkdir()
        for version in source["versions"].values():
            name = Path(version["path"]).name
            shutil.copyfile(OUT / version["path"], dest / "models" / name)
        source["active"] = "v1"
        source["previous"] = None
        source["canary"] = "v2"
        source["versions"]["v1"]["status"] = "working"
        source["versions"]["v2"]["status"] = "canary"
        write_json(dest / "registry.json", source)
        trial = ModelService(dest / "registry.json")
        candidate = trial.model_file("v2")
        with candidate.open("ab") as file:
            file.write(b"tampered")
        try:
            trial.promote("v2")
        except HTTPException as exc:
            if exc.status_code != 409 or "SHA256" not in str(exc.detail):
                raise
        else:
            raise AssertionError("Corrupt model was wrongly accepted")
        if trial.state["active"] != "v1":
            raise AssertionError("Failed candidate replaced active model")
        return "PASS: tampered candidate rejected HTTP 409, active v1 remained available"


def http_drill(service_url, monitor_url, per_address):
    """Real loopback HTTP calls, each of six main API addresses >=100 times."""
    counters = Counter()
    errors = []
    start = time.perf_counter()
    features = get_real_features()
    with httpx.Client(base_url=service_url, timeout=12, trust_env=False) as client:
        for address in ("/health", "/models", "/metrics"):
            for _ in range(per_address):
                response = client.get(address)
                counters[address] += 1
                if response.status_code != 200:
                    errors.append(f"{address} -> {response.status_code}")
        bad_cases = [
            ("missing", {}),
            ("type", {"features": "wrong"}),
            ("length", {"features": features[:-1]}),
            ("out_of_range", {"features": [1e9] + features[1:]}),
        ]
        contract = []
        for case, body in bad_cases:
            response = client.post("/predict", json=body)
            contract.append((case, response.status_code))
            if response.status_code != 422:
                errors.append(f"Expected HTTP 422 for {case}; got {response.status_code}")
        with httpx.Client(base_url=monitor_url, timeout=12, trust_env=False) as monitor:
            response = monitor.post("/capture")
            if response.status_code != 200:
                errors.append("monitor capture before switch failed")
        lock = threading.Lock()
        steps = {"during_switch_predict_success": 0, "during_switch_predict_total": 0}
        sync_start = threading.Barrier(2)
        switching = threading.Event()

        def request_predictions():
            with httpx.Client(base_url=service_url, timeout=12, trust_env=False) as local:
                sync_start.wait(timeout=10)
                for _ in range(per_address * 3):
                    overlapping = switching.is_set()
                    response = local.post("/predict", json={"features": features})
                    with lock:
                        counters["/predict"] += 1
                        if overlapping:
                            steps["during_switch_predict_total"] += 1
                            if response.status_code == 200:
                                steps["during_switch_predict_success"] += 1
                        if response.status_code != 200:
                            errors.append(f"predict -> {response.status_code}")

        def request_switches():
            with httpx.Client(base_url=service_url, timeout=12, trust_env=False) as local:
                with httpx.Client(base_url=monitor_url, timeout=12, trust_env=False) as monitor:
                    sync_start.wait(timeout=10)
                    switching.set()
                    for i in range(per_address):
                        p = local.post("/promote", json={"version": "v2"})
                        with lock:
                            counters["/promote"] += 1
                            if p.status_code != 200:
                                errors.append(f"promote {i} -> {p.status_code}")
                        if i == 0:
                            monitor.post("/capture")  # record real 'v2 working' status
                        r = local.post("/rollback")
                        with lock:
                            counters["/rollback"] += 1
                            if r.status_code != 200:
                                errors.append(f"rollback {i} -> {r.status_code}")
                    switching.clear()

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(request_predictions)
            b = pool.submit(request_switches)
            a.result()
            b.result()
        with httpx.Client(base_url=monitor_url, timeout=15, trust_env=False) as monitor:
            monitor.post("/capture")
            for address in ("/health", "/state", "/plot.png"):
                response = monitor.get(address)
                if response.status_code != 200:
                    errors.append(f"monitor {address} -> {response.status_code}")
        latest = client.get("/metrics").json()
    elapsed = time.perf_counter() - start
    if errors:
        raise AssertionError("HTTP drill errors: " + "; ".join(errors[:12]))
    expected = {
        "/health": per_address,
        "/models": per_address,
        "/metrics": per_address,
        "/predict": per_address * 3,
        "/promote": per_address,
        "/rollback": per_address,
    }
    if any(counters[name] < count for name, count in expected.items()):
        raise AssertionError(f"Not enough calls: {counters} vs {expected}")
    if latest["active"] != "v1" or latest["unexpected_failures"]:
        raise AssertionError(f"Active model was not restored or service failed: {latest}")
    if steps["during_switch_predict_total"] < 1:
        raise AssertionError("No prediction overlapped with promote/rollback; drill inconclusive")
    return {
        "counts": dict(counters),
        "successful": sum(counters.values()),
        "lost": len(errors),
        "success_rate": 1.0,
        "seconds": elapsed,
        "contracts": contract,
        "active_after_rollback": latest["active"],
        "service_metrics": latest,
        "during_switch": steps,
    }


def log_mlflow(drill, registry, skip):
    if skip:
        return "LOCAL_SMOKE_NO_MLFLOW"
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Missing MLflow: pip install -r requirements.txt") from exc
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("lab6_variant25")
    with mlflow.start_run(run_name="lab6_hot_switch_drill") as run:
        mlflow.log_params(
            {
                "variant": 25,
                "author": registry["author"],
                "code_commit": git_head(),
                "version_v1_sha": registry["versions"]["v1"]["sha256"],
                "version_v2_sha": registry["versions"]["v2"]["sha256"],
                "requests_per_endpoint": load_config().requests_per_endpoint,
            }
        )
        mlflow.log_metrics(
            {
                "successful": drill["successful"],
                "lost": drill["lost"],
                "success_rate": drill["success_rate"],
                "seconds": drill["seconds"],
            }
        )
        return run.info.run_id


def write_report(registry, drill, negative, run_id):
    OUT.mkdir(parents=True, exist_ok=True)
    counts = drill["counts"]
    lines = [
        "# Лабораторная работа 6 — FastAPI-сервис и бесшовная смена моделей",
        "",
        f"Вариант **25**, автор: {registry['author']}. Дата: {now()}. Код: `{git_head()}`.",
        f"Исходный CSV: `data/raw/breast_cancer.csv`, SHA-256 `{SOURCE_HASH}`.",
        "",
        "## API и валидация",
        "| Адрес | Метод | Назначение | Успешный код |",
        "|---|---|---|---|",
        "| `/health` | GET | Готовность сервиса и активная версия | 200 |",
        "| `/predict` | POST | 30 числовых признаков, вероятность malignant и уверенность | 200 |",
        "| `/metrics` | GET | Счётчики запросов, ошибки и p95 задержки | 200 |",
        "| `/models` | GET | Версии, статусы, SHA-256 и метрики | 200 |",
        "| `/promote` | POST | Продвинуть проверенную `v2` до 100% | 200 |",
        "| `/rollback` | POST | Вернуть прежнюю рабочую версию `v1` | 200 |",
        "",
        "`PredictRequest` (Pydantic): ровно 30 конечных чисел, границы по `train` с запасом. "
        "Ни метка класса, ни путь к модели клиентом не передаются. Неверные входы получают HTTP 422.",
        "",
        "## Реестр версий и переключение",
        "| Версия | Модель | SHA-256 | Brier по test | Конечный статус |",
        "|---|---|---|---:|---|",
    ]
    for name in ("v1", "v2"):
        meta = registry["versions"][name]
        lines.append(
            f"| {name} | `{meta['path']}` | `{meta['sha256']}` | "
            f"{meta['metrics']['brier']:.6f} | {meta['status']} |"
        )
    lines.extend(
        [
            "",
            "`v1` — обученная и калиброванная ML-модель из ЛР2. `v2` — та же архитектура "
            "с другими параметрами SGD, реально переобучена на train и калибровочной части.",
            "В реестре записаны этапы `preparing`, `ready`, `canary`, `working`, `retired`. "
            f"Кандидат `v2` сначала получает {registry['canary_share']:.0%} запросов; продвижение и откат меняют указатель "
            "под `RLock` без перезапуска, после проверки SHA-256. Текущие предсказания "
            "продолжают использовать ранее выбранный объект модели.",
            "",
            "## Фактическая нагрузка (loopback HTTP через Uvicorn)",
            "| HTTP-адрес | Успешные запросы |",
            "|---|---:|",
        ]
    )
    for addr in ("/health", "/predict", "/metrics", "/models", "/promote", "/rollback"):
        lines.append(f"| `{addr}` | {counts[addr]} |")
    lines.extend(
        [
            "",
            f"Всего успешных запросов: **{drill['successful']}**; ожидаемые 422 "
            f"не входят в знаменатель успешной нагрузки. Доля успеха **{drill['success_rate']:.2%}** "
            f"(требуется ≥ 99,9%), потеряно **{drill['lost']}** (требуется 0). "
            f"Время дрилла {drill['seconds']:.3f} с. Источник: `service_tests.log`, MLflow `{run_id}`.",
            f"В момент продвижения и отката выполнено {drill['during_switch']['during_switch_predict_total']} "
            f"предсказаний, из них успешных {drill['during_switch']['during_switch_predict_success']}. "
            "После отката активна `v1`. Одна последовательность `promote/rollback` "
            "включает две атомарные смены; повторена 100 раз.",
            "",
            "## Контрактные и негативные проверки",
            "| Неверный запрос | Фактический HTTP-код |",
            "|---|---:|",
        ]
    )
    for case, code in drill["contracts"]:
        lines.append(f"| {case} | {code} |")
    lines.extend(
        [
            "",
            f"Подмена байтов файла модели: **{negative}** (не затрагивает рабочую версию).",
            "Доказательства: `service_tests.log`, `registry.json` (хеши и история), "
            "`monitoring.log`, `monitor_history.jsonl`, `monitoring.png`.",
            "",
            "## Отдельный сервис мониторинга",
            "Второй FastAPI-процесс (`lab6_monitor.py`) опрашивает `/health`, `/metrics`, "
            "`/models`, записывает состояние и показатели в `monitor_history.jsonl` "
            "и `monitoring.log`, публикует `/health`, `/state` и `/plot.png`. "
            "График — `monitoring.png`, измерения получены во время реального дрилла.",
            "",
            "## Выводы",
            "1. Две модели имеют разные SHA-256 (`registry.json`).",
            f"2. Реальное переключение и откат прошли при {drill['during_switch']['during_switch_predict_total']} "
            "предсказаниях без потери (`service_tests.log`).",
            "3. Все четыре плохих входа отклонены с HTTP 422; повреждённая модель "
            "не продвигается (`service_tests.log`).",
            f"4. Успешность нагрузки {drill['success_rate']:.2%} — выше порога 99,9% "
            f"(`service_tests.log`, MLflow `{run_id}`).",
            "",
            "Запуск: `python lab6.py run` (два локальных Uvicorn-сервиса). "
            "Только API: `python -m uvicorn lab6:app --host 127.0.0.1 --port 8766`; "
            "мониторинг: `python -m uvicorn lab6_monitor:app --host 127.0.0.1 --port 8767`.",
        ]
    )
    (OUT / "lab6_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log_lines = [
        f"LAB6 actual loopback HTTP drill; time={now()}, commit={git_head()}",
        f"MLflow run_id={run_id}",
    ]
    for addr, count in counts.items():
        log_lines.append(f"HTTP {addr}: {count} successful requests")
    log_lines.extend(
        [
            f"success_rate={drill['success_rate']:.6f}; lost={drill['lost']}; seconds={drill['seconds']:.4f}",
            f"during_switch_predict_total={drill['during_switch']['during_switch_predict_total']}",
            f"during_switch_predict_success={drill['during_switch']['during_switch_predict_success']}",
            *[f"EXPECTED HTTP {code} for {case}" for case, code in drill["contracts"]],
            negative,
        ]
    )
    (OUT / "service_tests.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


def run(skip_mlflow=False):
    settings = load_config()
    prepare(force=True)
    for old in ("monitor_history.jsonl", "monitoring.log", "monitoring.png"):
        (OUT / old).unlink(missing_ok=True)
    port = find_port()
    monitor_port = find_port()
    while monitor_port == port:
        monitor_port = find_port()
    # Uvicorn always listens on loopback. No public service and no credentials required.
    service_url, monitor_url = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{monitor_port}"
    env = dict(__import__("os").environ, LAB6_SERVICE_URL=service_url)
    service = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lab6:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    monitor = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lab6_monitor:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(monitor_port),
            "--log-level",
            "error",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        await_server(service_url)
        await_server(monitor_url)
        drill = http_drill(service_url, monitor_url, settings.requests_per_endpoint)
    finally:
        for process in (service, monitor):
            if process.poll() is None:
                process.terminate()
        for process in (service, monitor):
            try:
                process.communicate(timeout=6)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    negative = negative_hash_control()
    run_id = log_mlflow(drill, registry, skip_mlflow)
    write_report(registry, drill, negative, run_id)
    if not skip_mlflow:
        import mlflow

        with mlflow.start_run(run_id=run_id):
            for name in (
                "lab6_report.md",
                "service_tests.log",
                "registry.json",
                "monitoring.png",
                "monitoring.log",
            ):
                mlflow.log_artifact(str(OUT / name))
    print(
        f"PASS: {drill['successful']} real HTTP calls, success={drill['success_rate']:.2%}, lost={drill['lost']}"
    )
    print(
        f"PASS: /promote and /rollback x{settings.requests_per_endpoint}; active={registry['active']}"
    )
    print(f"PASS: corrupted candidate refused; monitor recorded snapshots; MLflow={run_id}")
    print("PASS: reports/LAB6/ generated")


def verify():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for name, meta in registry["versions"].items():
        digest = sha256(OUT / meta["path"])
        if digest != meta["sha256"]:
            raise AssertionError(f"Invalid SHA256 for {name}")
        obj = joblib.load(OUT / meta["path"])
        pred = obj.predict_proba(np.asarray([get_real_features()], dtype=float))
        if pred.shape != (1, 2):
            raise AssertionError(f"Invalid inference for {name}")
        print(f"PASS {name}: SHA256={digest}, probabilities={pred[0].tolist()}")
    for name in ("lab6_report.md", "service_tests.log", "monitoring.log", "monitoring.png"):
        if not (OUT / name).is_file():
            raise AssertionError(f"Missing evidence file: {name}")
    if registry["active"] != "v1":
        raise AssertionError("Rollback did not restore v1")
    print("PASS: validator, report, monitor and rollback evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "verify"))
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Test locally without MLflow; not for submission"
    )
    args = parser.parse_args()
    if args.command == "prepare":
        state = prepare(force=True)
        print("PASS: prepared v1 and v2", [v["sha256"] for v in state["versions"].values()])
    elif args.command == "run":
        run(skip_mlflow=args.no_mlflow)
    else:
        verify()


if __name__ == "__main__":
    main()
