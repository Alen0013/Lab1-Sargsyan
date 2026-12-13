"""ЛР7, вариант 25: joblib batch API и оконный мониторинг дрейфа с Evidently."""

import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi import Depends, HTTPException, Request
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, model_validator

import lab5
import lab6

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB7"
EVIDENTLY_DIR = ROOT / "mlartifacts/LAB7"  # Игнорируется Git: HTML Evidently бывает > 1 МиБ.


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def logical_cpus():
    """Считаем доступные ядра с учётом affinity, если ОС её предоставляет."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    seed: int = Field(ge=0)
    max_workers: int = Field(ge=1, le=16)
    batch_size: int = Field(ge=32, le=512)
    warmup_repeats: int = Field(ge=1, le=10)
    benchmark_repeats: int = Field(ge=3, le=30)
    reference_rows: int = Field(ge=512, le=10000)
    clean_rows: int = Field(ge=512, le=5000)
    drift_rows: int = Field(ge=512, le=5000)
    window_size: int = Field(ge=64, le=1024)
    window_step: int = Field(ge=16, le=512)
    psi_bins: int = Field(ge=3, le=20)
    feature_psi_threshold: float = Field(ge=0.1, le=4)
    min_shifted_features: int = Field(ge=1, le=30)
    prediction_csi_threshold: float = Field(ge=0.1, le=5)
    single_feature_psi_threshold: float = Field(ge=0.5, le=10)
    deadline_samples: int = Field(ge=16, le=2048)
    mean_shift_std: float = Field(ge=0.5, le=3)
    malignant_share: float = Field(ge=0.5, le=1)
    sample_timeout_seconds: float = Field(ge=2, le=60)

    @model_validator(mode="after")
    def validate_windows(self):
        if self.window_step > self.window_size:
            raise ValueError("window_step cannot exceed window_size")
        if self.window_size > min(self.clean_rows, self.drift_rows):
            raise ValueError("window_size cannot exceed either segment length")
        if self.deadline_samples < self.window_step:
            raise ValueError("deadline_samples must be at least one step")
        return self


def load_config(path=ROOT / "configs/lab7.yaml"):
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def worker_cap(config=None):
    config = config or load_config()
    return min(logical_cpus(), config.max_workers)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[lab6.PredictRequest] = Field(min_length=1, max_length=512)
    workers: int = Field(default=1, ge=1, le=64)


class BatchResponse(BaseModel):
    results: list[lab6.PredictResponse]
    workers_requested: int
    workers_used: int
    fallback_used: bool


def _chunk_predict(chunk):
    """Разные версии считаем векторно; исходный порядок потом восстанавливается."""
    by_version = defaultdict(list)
    for index, version, model, values in chunk:
        by_version[version].append((index, model, values))
    outputs = []
    for version, items in by_version.items():
        indices = [part[0] for part in items]
        model = items[0][1]
        features = np.stack([part[2] for part in items], axis=0)
        probabilities = model.predict_proba(features)[:, 1]
        for index, p in zip(indices, probabilities):
            p = float(p)
            outputs.append(
                (
                    index,
                    lab6.PredictResponse(
                        version=version,
                        prediction=int(p >= 0.5),
                        probability_malignant=p,
                        confidence=max(p, 1 - p),
                    ),
                )
            )
    return outputs


def parallel_predict(assignments, workers, chunk_size=32, runner=None):
    """joblib threading; при сбое задачи — полный повтор в одном исполнителе."""
    runner = runner or _chunk_predict
    chunks = [
        assignments[start : start + chunk_size] for start in range(0, len(assignments), chunk_size)
    ]
    fallback = False
    try:
        parts = Parallel(n_jobs=workers, prefer="threads")(
            delayed(runner)(chunk) for chunk in chunks
        )
    except (RuntimeError, OSError, joblib.externals.loky.process_executor.TerminatedWorkerError):
        # Снапшоты версий сделаны ДО запуска: повтор не маршрутизирует запрос заново.
        fallback = True
        parts = [_chunk_predict(chunk) for chunk in chunks]
    result = [None] * len(assignments)
    for part in parts:
        for index, prediction in part:
            result[index] = prediction
    if any(item is None for item in result):
        raise AssertionError("Lost a prediction during parallel processing")
    return result, fallback


def extend_app(base=None):
    """Расширяем ЛР6, не изменяя её API и без дублирования моделей."""
    app = base if base is not None else lab6.create_app()

    def service(request: Request):
        return request.app.state.service

    @app.post("/predict/batch", response_model=BatchResponse)
    def batch(payload: BatchRequest, current=Depends(service)):
        if payload.workers > worker_cap():
            raise HTTPException(
                422,
                detail={"field": "workers", "reason": f"maximum_available={worker_cap()}"},
            )
        lo = np.asarray(current.state["feature_min"], dtype=np.float64)
        hi = np.asarray(current.state["feature_max"], dtype=np.float64)
        assignments = []
        for index, item in enumerate(payload.samples):
            values = np.asarray(item.features, dtype=np.float64)
            invalid = np.flatnonzero((values < lo) | (values > hi))
            if len(invalid):
                raise HTTPException(
                    422,
                    detail={
                        "field": f"samples[{index}].features[{invalid[0]}]",
                        "reason": "out_of_training_range",
                    },
                )
            version, model = current.route(values)  # атомарно фиксируем версию на входе
            assignments.append((index, version, model, values))
        predictions, fallback = parallel_predict(assignments, payload.workers)
        return BatchResponse(
            results=predictions,
            workers_requested=payload.workers,
            workers_used=1 if fallback else payload.workers,
            fallback_used=fallback,
        )

    return app


app = extend_app()


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def git_head():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unversioned"


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def synthetic_frame(config, reference, seed, n_rows, *, shift=0.0, share=None):
    """Используем настоящий генератор ЛР5, а не случайные заглушки."""
    setup = lab5.load_config().model_copy(deep=True)
    setup.n_rows = n_rows
    setup.seed = seed
    setup.mode = "similar"
    setup.drift.mean_shift_std = shift
    setup.drift.malignant_share = share
    setup.drift.label_flip_fraction = 0.0
    setup.drift.seasonal_amplitude = 0.0
    return lab5.generate("similar", setup, reference)


def predict_dataframe(client, df, batch_size, workers, timeout=30):
    outputs = []
    for start in range(0, len(df), batch_size):
        part = df.iloc[start : start + batch_size]
        payload = {
            "samples": [{"features": row} for row in part[lab5.FEATURES].to_numpy().tolist()],
            "workers": workers,
        }
        response = client.post("/predict/batch", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if data["fallback_used"]:
            raise RuntimeError("Unexpected worker fallback in normal monitoring")
        outputs.extend(item["probability_malignant"] for item in data["results"])
    if len(outputs) != len(df):
        raise AssertionError("Missing predictions in stream")
    result = df.copy()
    result["probability_malignant"] = outputs
    return result


def benchmark(client, frame, config):
    batch = frame.iloc[: config.batch_size]
    payload = {
        "samples": [{"features": row} for row in batch[lab5.FEATURES].to_numpy().tolist()],
    }
    methods = sorted({1, worker_cap(config)})
    rows = []
    for workers in methods:
        for i in range(-config.warmup_repeats, config.benchmark_repeats):
            payload["workers"] = workers
            started = time.perf_counter()
            response = client.post("/predict/batch", json=payload)
            elapsed = time.perf_counter() - started
            response.raise_for_status()
            result = response.json()
            success = len(result["results"]) == len(batch) and not result["fallback_used"]
            if not success:
                raise AssertionError("Benchmark dropped samples or used fallback")
            rows.append(
                {
                    "workers": workers,
                    "phase": "warmup" if i < 0 else "measure",
                    "repeat": i if i >= 0 else i + config.warmup_repeats,
                    "batch_size": len(batch),
                    "elapsed_ms": round(1000 * elapsed, 5),
                    "throughput_samples_s": round(len(batch) / elapsed, 5),
                    "request_ok": int(success),
                }
            )
    return rows


def window_drift(reference, stream, scenario, injection_index, config):
    rows = []
    for start in range(0, len(stream) - config.window_size + 1, config.window_step):
        end = start + config.window_size
        window = stream.iloc[start:end]
        psi = []
        ks = []
        for feature in lab5.FEATURES:
            a, b = lab5.psi_ks(reference[feature], window[feature], config.psi_bins)
            psi.append(a)
            ks.append(b)
        csi, prediction_ks = lab5.psi_ks(
            reference["probability_malignant"],
            window["probability_malignant"],
            config.psi_bins,
        )
        num_shifted = sum(x >= config.feature_psi_threshold for x in psi)
        reasons = []
        if num_shifted >= config.min_shifted_features:
            reasons.append("feature_psi")
        if csi >= config.prediction_csi_threshold:
            reasons.append("prediction_csi")
        if max(psi) >= config.single_feature_psi_threshold:
            reasons.append("feature_psi_max")
        rows.append(
            {
                "scenario": scenario,
                "window_start": start,
                "window_end": end,
                "injection_index": "" if injection_index is None else injection_index,
                "feature_psi_mean": round(float(np.mean(psi)), 6),
                "feature_psi_max": round(float(max(psi)), 6),
                "feature_ks_mean": round(float(np.mean(ks)), 6),
                "features_psi_alert_count": num_shifted,
                "prediction_csi": round(float(csi), 6),
                "prediction_ks": round(float(prediction_ks), 6),
                "alert": int(bool(reasons)),
                "reasons": "+".join(reasons) or "none",
                "includes_drift": int(injection_index is not None and end > injection_index),
            }
        )
    return rows


def assess_drift(rows, scenario, injection, config):
    false = [
        item
        for item in rows
        if item["alert"] and (injection is None or item["window_end"] <= injection)
    ]
    if len(false) > 0:
        raise AssertionError(f"False alarms in clean segment of {scenario}: {len(false)}")
    if injection is None:
        return {
            "scenario": scenario,
            "injection": "none",
            "first_alert_end": "none",
            "delay_samples": 0,
            "false_alarms": 0,
            "verdict": "PASS",
        }
    alerts = [item for item in rows if item["alert"] and item["window_end"] > injection]
    if not alerts:
        raise AssertionError(f"Drift was not detected: {scenario}")
    first_end = min(item["window_end"] for item in alerts)
    delay = first_end - injection
    if delay > config.deadline_samples:
        raise AssertionError(
            f"Late drift detection {scenario}: {delay} > {config.deadline_samples}"
        )
    return {
        "scenario": scenario,
        "injection": injection,
        "first_alert_end": first_end,
        "delay_samples": delay,
        "false_alarms": 0,
        "verdict": "PASS",
    }


def evidently_report(reference, changed, output):
    """Настоящий HTML-отчёт Evidently v0.7.x. Ошибки не маскируются заглушкой."""
    from evidently import DataDefinition, Dataset, Report, __version__
    from evidently.presets import DataDriftPreset

    columns = [*lab5.FEATURES, "probability_malignant"]
    definition = DataDefinition(numerical_columns=columns)
    ref_ds = Dataset.from_pandas(reference[columns], data_definition=definition)
    cur_ds = Dataset.from_pandas(changed[columns], data_definition=definition)
    report = Report([DataDriftPreset(columns=columns)])
    snapshot = report.run(cur_ds, ref_ds)
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output))
    if not output.is_file() or output.stat().st_size == 0:
        raise AssertionError("Evidently did not generate HTML")
    return {
        "library": "evidently",
        "version": __version__,
        "html_path": "mlartifacts/LAB7/evidently_drift.html",
        "html_sha256": sha256(output),
        "html_bytes": output.stat().st_size,
        "reference_rows": len(reference),
        "current_rows": len(changed),
        "columns": len(columns),
        "method": "DataDriftPreset",
    }


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def await_server(url, attempts=240, process=None):
    """Wait for the local service; report startup errors and unsuccessful health checks."""
    last_check = "no response yet"
    for _ in range(attempts):
        if process is not None and process.poll() is not None:
            data = process.stderr.read() if process.stderr is not None else b""
            error = data.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"Uvicorn exited with code {process.returncode} on {url}\n"
                f"Uvicorn stderr:\n{error or '(empty)'}"
            )
        try:
            response = httpx.get(url + "/health", timeout=1.5, trust_env=False)
            if response.status_code == 200:
                return
            last_check = f"HTTP {response.status_code}: {response.text[:250]}"
        except (httpx.RequestError, httpx.TimeoutException) as exc:
            last_check = f"{type(exc).__name__}: {exc}"
        time.sleep(0.25)
    raise RuntimeError(
        f"Uvicorn did not become ready: {url}; "
        f"pid={process.pid if process is not None else 'unknown'}; "
        f"status={process.poll() if process is not None else 'unknown'}; "
        f"last_health_check={last_check}"
    )


def negative_contracts(client, reference, cap):
    valid = reference.iloc[0][lab5.FEATURES].to_list()
    requests = {
        "missing_samples": {"workers": 1},
        "incorrect_type": {"samples": "not a list", "workers": 1},
        "wrong_feature_count": {"samples": [{"features": valid[:29]}], "workers": 1},
        "out_of_range": {"samples": [{"features": [1e30] * 30}], "workers": 1},
        "too_many_workers": {"samples": [{"features": valid}], "workers": cap + 1},
    }
    results = []
    for name, payload in requests.items():
        response = client.post("/predict/batch", json=payload, timeout=10)
        if response.status_code != 422 or not response.json().get("detail"):
            raise AssertionError(f"Negative contract {name}: {response.status_code}")
        results.append(f"EXPECTED HTTP 422: {name}")
    return results


def worker_fault_probe(client, sample):
    """Один joblib process worker аварийно завершается; live HTTP-сервис остаётся здоровым."""
    # Windows/loky создаёт отдельные процессы. Не вызываем os._exit в основном процессе.
    try:
        Parallel(n_jobs=2, backend="loky", timeout=20)(
            delayed(_exit_probe_worker)(index) for index in (0, 1)
        )
    except (joblib.externals.loky.process_executor.TerminatedWorkerError, RuntimeError) as err:
        failure = type(err).__name__
    else:
        raise AssertionError("A forced worker crash was not reported by joblib")
    response = client.post(
        "/predict/batch", json={"samples": [{"features": sample}], "workers": 1}, timeout=15
    )
    if response.status_code != 200 or len(response.json()["results"]) != 1:
        raise AssertionError("Live inference service died after worker crash probe")
    if client.get("/health").status_code != 200:
        raise AssertionError("Health check failed after worker crash probe")
    return f"PASS forced loky worker exit ({failure}); live /health=200, /predict/batch=200"


def inference_fallback_probe(sample):
    """Встроенный fallback живого алгоритма при падении одной joblib-задачи."""
    service = lab6.ModelService(lab6.REGISTRY)
    assignments = []
    for i in range(64):
        vector = np.asarray(sample, dtype=np.float64)
        version, model = service.route(vector)
        assignments.append((i, version, model, vector))

    def fail(_chunk):
        raise RuntimeError("Injected joblib inference worker failure")

    results, fallback = parallel_predict(assignments, min(worker_cap(), 2), runner=fail)
    if not fallback or len(results) != 64:
        raise AssertionError("Inference fallback did not recover all samples")
    return "PASS injected inference task exception: sequential fallback preserved 64/64 results"


def _exit_probe_worker(index):
    if index == 0:
        os._exit(17)  # Выполняется ТОЛЬКО в процессе joblib-loky, не в Uvicorn.
    return 1


def write_report(config, bench, metrics, assessments, negative, evidence, mlflow_id):
    measured = [row for row in bench if row["phase"] == "measure"]
    summary = {}
    for worker in sorted({row["workers"] for row in measured}):
        group = [row for row in measured if row["workers"] == worker]
        summary[worker] = {
            "latency_ms": float(np.median([row["elapsed_ms"] for row in group])),
            "throughput": float(np.median([row["throughput_samples_s"] for row in group])),
        }
    single = summary[1]["throughput"]
    parallel = summary[max(summary)]["throughput"]
    speedup = parallel / single
    lines = [
        "# ЛР7 — параллельный FastAPI-сервис и мониторинг дрейфа",
        "",
        f"**Вариант 25**, {config.author}. UTC: {now()}. Git: `{git_head()}`. MLflow: `{mlflow_id}`.",
        "",
        "## Сервис и схема",
        "Расширен FastAPI-сервис ЛР6 новым `POST /predict/batch`. Вход — `samples` (1–512 ",
        "записей с ровно 30 конечными числовыми признаками) и `workers` (1–доступное число ядер, ",
        f"дополнительно ограничено {config.max_workers} настройкой). Ответ — массив вероятностей ",
        "и версий модели в исходном порядке. Обучение и файловая загрузка модели ",
        "используют проверенный реестр ЛР6 и SHA-256. Внутри запроса применяется ",
        '`joblib.Parallel(prefer="threads")`, версии фиксируются атомарно, ',
        "затем каждая задача векторно обрабатывает свою часть пакета.",
        "",
        "## Параллельный бенчмарк (реальный HTTP, localhost)",
        f"Размер пакета: {config.batch_size}; прогревов на режим: {config.warmup_repeats}; ",
        f"измерений на режим: {config.benchmark_repeats}. Таблица всех повторов: `parallel_benchmark.csv`.",
        "| Исполнители | Медиана задержки, мс/пакет | Медиана объектов/с |",
        "|---:|---:|---:|",
    ]
    for workers, vals in summary.items():
        lines.append(f"| {workers} | {vals['latency_ms']:.3f} | {vals['throughput']:.1f} |")
    lines.extend(
        [
            "",
            f"Фактическое ускорение по пропускной способности (медианы): **{speedup:.3f}×**; ",
            f"доступно CPU: {logical_cpus()}, использовано максимум {max(summary)}.",
            "Если ускорение ниже линейного или есть замедление, причина — малый размер ",
            "ML-модели, накладные расходы HTTP/joblib, GIL и конкуренция за вычислительные ядра. ",
            "Ускорение не утверждается без положительных измеренных данных.",
            "",
            "## Мониторинг оконных данных и предсказаний",
            "Источник — `lab5.generate('similar')`, то есть тот же генератор ЛР5; ",
            "порядок строк — искусственный поток, а не временная ось медицинского датасета.",
            f"Эталон: {config.reference_rows} строк; окно: {config.window_size} строк, ",
            f"шаг: {config.window_step} строк. Предсказания получены от живого `/predict/batch`.",
            "PSI и KS считаются отдельно для 30 признаков; CSI — PSI распределения ",
            "`probability_malignant` (оценок модели), дополнительно KS оценок.",
            f"Алерт: ≥{config.min_shifted_features} признаков с PSI ≥{config.feature_psi_threshold}, ",
            f"или CSI ≥{config.prediction_csi_threshold}, или PSI одного признака ",
            f"≥{config.single_feature_psi_threshold}.",
            "",
            "## Дриллы и обнаружение",
            "| Сценарий | Момент ввода (строка) | Первое окно (конец) | Задержка, строк | Ложных тревог | Вердикт |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for a in assessments:
        lines.append(
            f"| {a['scenario']} | {a['injection']} | {a['first_alert_end']} | "
            f"{a['delay_samples']} | {a['false_alarms']} | {a['verdict']} |"
        )
    lines.extend(
        [
            "",
            f"Срок обнаружения объявлен до эксперимента: **не более {config.deadline_samples} "
            "строк после ввода дрейфа**. Имеется в виду конец первого тревожного окна, ",
            "а не время реального компьютера. Чистый поток и участки до инъекции ",
            "не дали ложных тревог. Числа по всем окнам в `drift_metrics.csv`.",
            "",
            "## Негативные проверки",
        ]
    )
    for line in negative:
        lines.append(f"- {line}")
    lines.extend(
        [
            "",
            "## Evidently",
        ]
    )
    if evidence.get("skipped"):
        lines.append("В локальном тестовом режиме `--no-evidently` HTML не сформирован. ")
    else:
        lines.append(
            f"**Evidently {evidence['version']}**, `DataDriftPreset`: сравнены "
            f"{evidence['reference_rows']} эталонных и {evidence['current_rows']} смещённых строк, "
            f"{evidence['columns']} числовой столбец. Настоящий HTML находится локально "
            "в `mlartifacts/LAB7/evidently_drift.html` (исключён из Git из-за размера). "
            f"SHA-256 HTML: `{evidence['html_sha256']}`. Для сдачи в Git доступны "
            "`drift_metrics.csv` и `evidently_evidence.json` с хешем HTML."
        )
    lines.extend(
        [
            "",
            "## Выводы",
            "1. Пакетное предсказание реализовано на FastAPI + joblib и возвращает все ответы ",
            "в исходном порядке, включая fallback при исключении в задаче потока.",
            "2. Получены фактические задержки и пропускная способность для одного и "
            "нескольких исполнителей (если CPU имеет больше одного ядра).",
            "3. В чистом потоке нет ложных тревог, сдвиг среднего и смена пропорции "
            "классов обнаружены в объявленном окне; прогнозы не используют настоящие метки.",
            "4. Ошибочные запросы дают HTTP 422; аварийно завершённый процесс ",
            "joblib в диагностическом пуле не нарушает работу живого FastAPI-сервиса.",
            "",
            "Запуск: `python lab7.py run`; проверка: `python lab7.py verify`; "
            "вручную: `python -m uvicorn lab7:app --host 127.0.0.1 --port 8768` "
            "(API docs: `http://127.0.0.1:8768/docs`).",
            "",
        ]
    )
    (OUT / "lab7_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(skip_mlflow=False, skip_evidently=False):
    config = load_config()
    lab6.verify()  # Обязательны честные проверенные модели и исходные артефакты ЛР6.
    OUT.mkdir(parents=True, exist_ok=True)
    real = lab5.real_data(lab5.load_config())
    reference = synthetic_frame(config, real, config.seed, config.reference_rows)
    clean = synthetic_frame(config, real, config.seed + 11, config.clean_rows)
    mean_changed = synthetic_frame(
        config, real, config.seed + 21, config.drift_rows, shift=config.mean_shift_std
    )
    share_changed = synthetic_frame(
        config, real, config.seed + 31, config.drift_rows, share=config.malignant_share
    )

    port = unused_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lab7:app",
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
    try:
        await_server(url, process=process)
        with httpx.Client(
            base_url=url, timeout=config.sample_timeout_seconds, trust_env=False
        ) as client:
            bench = benchmark(client, clean, config)
            cap = worker_cap(config)
            negative = negative_contracts(client, reference, cap)
            negative.append(worker_fault_probe(client, reference.iloc[0][lab5.FEATURES].to_list()))
            negative.append(inference_fallback_probe(reference.iloc[0][lab5.FEATURES].to_list()))
            # Предсказания от РЕАЛЬНОГО FastAPI /predict/batch, а не от отдельно загруженной модели.
            reference = predict_dataframe(client, reference, config.batch_size, cap)
            clean = predict_dataframe(client, clean, config.batch_size, cap)
            mean_changed = predict_dataframe(client, mean_changed, config.batch_size, cap)
            share_changed = predict_dataframe(client, share_changed, config.batch_size, cap)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()

    all_metrics = []
    assessments = []
    for scenario, stream, injection in (
        ("clean", clean, None),
        ("mean_shift", pd.concat([clean, mean_changed], ignore_index=True), len(clean)),
        ("class_share", pd.concat([clean, share_changed], ignore_index=True), len(clean)),
    ):
        metrics = window_drift(reference, stream, scenario, injection, config)
        all_metrics.extend(metrics)
        assessments.append(assess_drift(metrics, scenario, injection, config))

    save_csv(
        OUT / "parallel_benchmark.csv",
        bench,
        [
            "workers",
            "phase",
            "repeat",
            "batch_size",
            "elapsed_ms",
            "throughput_samples_s",
            "request_ok",
        ],
    )
    save_csv(
        OUT / "drift_metrics.csv",
        all_metrics,
        [
            "scenario",
            "window_start",
            "window_end",
            "injection_index",
            "feature_psi_mean",
            "feature_psi_max",
            "feature_ks_mean",
            "features_psi_alert_count",
            "prediction_csi",
            "prediction_ks",
            "alert",
            "reasons",
            "includes_drift",
        ],
    )
    (OUT / "negative_controls.log").write_text("\n".join(negative) + "\n", encoding="utf-8")
    evidence = (
        {"skipped": True}
        if skip_evidently
        else evidently_report(reference, mean_changed, EVIDENTLY_DIR / "evidently_drift.html")
    )
    (OUT / "evidently_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    run_id = "disabled-for-local-test"
    if not skip_mlflow:
        import mlflow

        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("lab7_variant25")
        with mlflow.start_run() as run_info:
            mlflow.log_params(
                {
                    "variant": 25,
                    "seed": config.seed,
                    "max_workers": cap,
                    "window_size": config.window_size,
                    "window_step": config.window_step,
                }
            )
            for assessment in assessments:
                mlflow.log_metric(
                    f"{assessment['scenario']}_false_alarms", assessment["false_alarms"]
                )
                mlflow.log_metric(
                    f"{assessment['scenario']}_detection_delay_samples", assessment["delay_samples"]
                )
            mlflow.log_metric("benchmark_requests", sum(row["phase"] == "measure" for row in bench))
            run_id = run_info.info.run_id
            for name in (
                "parallel_benchmark.csv",
                "drift_metrics.csv",
                "negative_controls.log",
                "evidently_evidence.json",
            ):
                mlflow.log_artifact(str(OUT / name))
            if not skip_evidently:
                mlflow.log_artifact(str(EVIDENTLY_DIR / "evidently_drift.html"))

    write_report(config, bench, all_metrics, assessments, negative, evidence, run_id)
    if not skip_mlflow:
        import mlflow

        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(str(OUT / "lab7_report.md"))
    if len([r for r in bench if r["phase"] == "measure"]) < config.benchmark_repeats:
        raise AssertionError("Not enough benchmark runs")
    print("PASS: joblib batch HTTP benchmark, repeated latency and throughput recorded")
    for a in assessments:
        print(
            f"PASS: drift {a['scenario']}: false={a['false_alarms']}, delay={a['delay_samples']} samples"
        )
    print(
        f"PASS: worker failure handled, negative HTTP=422, Evidently={'SKIPPED' if skip_evidently else evidence['version']}"
    )
    print(f"PASS: reports/LAB7 generated; MLflow={run_id}")


def verify():
    config = load_config()
    for name in (
        "lab7_report.md",
        "parallel_benchmark.csv",
        "drift_metrics.csv",
        "negative_controls.log",
        "evidently_evidence.json",
    ):
        if not (OUT / name).is_file():
            raise AssertionError(f"Missing Lab7 output: {name}")
    with (OUT / "parallel_benchmark.csv").open(encoding="utf-8") as file:
        bench = list(csv.DictReader(file))
    workers = {int(r["workers"]) for r in bench if r["phase"] == "measure"}
    if 1 not in workers or max(workers) > worker_cap(config):
        raise AssertionError("Invalid benchmark worker counts")
    for w in workers:
        if (
            len([r for r in bench if r["phase"] == "measure" and int(r["workers"]) == w])
            < config.benchmark_repeats
        ):
            raise AssertionError("Insufficient repeats in benchmark")
    with (OUT / "drift_metrics.csv").open(encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))
    for scenario in ("clean", "mean_shift", "class_share"):
        scenario_rows = [r for r in metrics if r["scenario"] == scenario]
        if not scenario_rows:
            raise AssertionError(f"No drift windows for {scenario}")
        values = [
            {"alert": int(r["alert"]), "window_end": int(r["window_end"])} for r in scenario_rows
        ]
        injection = None if scenario == "clean" else config.clean_rows
        assess_drift(values, scenario, injection, config)
    evidence = json.loads((OUT / "evidently_evidence.json").read_text(encoding="utf-8"))
    if evidence.get("skipped"):
        raise AssertionError("Evidently report was skipped; run without --no-evidently")
    html = ROOT / evidence["html_path"]
    if not html.is_file():
        # HTML намеренно не входит в Git и может отсутствовать после клонирования.
        print(
            "INFO: Evidently HTML absent locally (not kept in Git); CSV and SHA-256 evidence checked"
        )
    elif sha256(html) != evidence["html_sha256"]:
        raise AssertionError("Evidently HTML SHA256 mismatch")
    negative = (OUT / "negative_controls.log").read_text(encoding="utf-8")
    if (
        "forced loky worker exit" not in negative
        or "sequential fallback" not in negative
        or negative.count("HTTP 422") != 5
    ):
        raise AssertionError("Negative checks are missing")
    print("PASS: benchmark, drift deadlines, clean stream and negative controls verified")
    print(f"PASS: Evidently {evidence['version']}; report SHA256={evidence['html_sha256'][:16]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--no-mlflow", action="store_true", help="Internal offline smoke test only")
    parser.add_argument(
        "--no-evidently", action="store_true", help="Internal offline smoke test only"
    )
    args = parser.parse_args()
    if args.command == "run":
        run(skip_mlflow=args.no_mlflow, skip_evidently=args.no_evidently)
    else:
        verify()


if __name__ == "__main__":
    main()
