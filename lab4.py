"""ЛР4, вариант 25: валидатор ML-модели, full и chunks.

Используется сохранённая модель ЛР2. Статистики и пороги не зависят от test.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import psutil
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lab2 import Reader, check_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB4"
KINDS = ("mean_shift", "outlier", "label_flip", "unknown_category")
METRICS = ("reject_precision", "reject_recall", "false_reject_rate", "roc_auc")
HIST_BINS = 500


class Config(BaseModel):
    """Параметры, отклоняющие ошибочные настройки до чтения данных."""

    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    data_path: str = Field(min_length=1)
    model_path: str = Field(min_length=1)
    chunk_size: int = Field(ge=2, le=4096)
    seed: int = Field(ge=0)
    test_fraction: float = Field(gt=0, lt=0.5)
    calibration_fraction: float = Field(gt=0, lt=0.5)
    method: Literal["diagonal_mahalanobis"] = "diagonal_mahalanobis"
    distance_threshold: float = Field(gt=0)
    confidence_threshold: float = Field(ge=0.5, lt=1)
    covariance_regularization: float = Field(gt=0, lt=1)
    mean_shift_std: float = Field(gt=0)
    outlier_std: float = Field(gt=0)
    min_foreign_recall: float = Field(ge=0, le=1)
    max_false_reject_rate: float = Field(ge=0, le=1)
    stat_tolerance: float = Field(gt=0, le=1e-4)
    max_stream_rss_growth_mb: float = Field(gt=0, le=64)

    @model_validator(mode="after")
    def splits(self):
        if self.test_fraction + self.calibration_fraction >= 0.8:
            raise ValueError("Для обучения должно оставаться не менее 20% данных")
        if not self.author.strip():
            raise ValueError("Имя автора не заполнено")
        return self


def load_config(path=ROOT / "configs/lab4.yaml"):
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as inp:
        for block in iter(lambda: inp.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    p = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return p.stdout.strip() if p.returncode == 0 else "unversioned"


def model_path(config):
    return (ROOT / config.model_path).resolve()


def load_model(config):
    path = model_path(config)
    if not path.is_file():
        raise FileNotFoundError(f"Модель ЛР2 не найдена: {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise ValueError("У модели ЛР2 отсутствует predict_proba")
    return model


def fit_stats(mode, config):
    """Память O(2*30); никакой calibration/test при вычислении статистик."""
    counts = np.zeros(2, dtype=np.int64)
    sums = np.zeros((2, 30), dtype=np.float64)
    squares = np.zeros((2, 30), dtype=np.float64)
    reader = Reader(mode, config)
    for x, y, part in reader.rows():
        train = part == "train"
        for klass in (0, 1):
            batch = x[train & (y == klass)]
            counts[klass] += len(batch)
            if len(batch):
                sums[klass] += batch.sum(axis=0)
                squares[klass] += np.square(batch).sum(axis=0)
    if np.min(counts) < 2:
        raise ValueError("Недостаточно train-данных для каждого класса")
    means = sums / counts[:, None]
    variances = np.maximum(squares / counts[:, None] - np.square(means), 1e-10)
    pooled = np.average(variances, axis=0, weights=counts)
    variances += config.covariance_regularization * pooled[None, :]
    return {"counts": counts, "means": means, "variances": variances}


def check_features(x):
    """Проверка формы и типов: чужие категории не принимаются без объяснения."""
    try:
        matrix = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("UNSUPPORTED_CATEGORY: ожидаются числовые признаки") from exc
    if matrix.ndim != 2 or matrix.shape[1] != 30:
        raise ValueError("BAD_FEATURE_SHAPE: ожидаются ровно 30 признаков")
    if not np.isfinite(matrix).all():
        raise ValueError("NON_FINITE_FEATURES: обнаружены NaN/Inf")
    return matrix


def score_samples(x, model, stats, config, observed_labels=None):
    """Больший score => больше оснований отклонить. Порог score > 1."""
    x = check_features(x)
    variance = stats["variances"]
    mean = stats["means"]
    # Минимальное расстояние до двух классов, ковариации диагональные.
    squared = np.square(x[:, None, :] - mean[None, :, :]) / variance[None, :, :]
    distance = np.sqrt(np.min(squared.sum(axis=2), axis=1))
    probabilities = model.predict_proba(x)[:, 1]
    confidence = np.maximum(probabilities, 1 - probabilities)
    score = np.maximum(
        distance / config.distance_threshold,
        config.confidence_threshold / np.maximum(confidence, 1e-12),
    )
    if observed_labels is not None:
        observed_labels = np.asarray(observed_labels)
        if observed_labels.shape != (len(x),) or not np.isin(observed_labels, [0, 1]).all():
            raise ValueError("BAD_LABELS: метки должны быть 0/1")
        # Аудит при наличии метки; без известной метки переворот определить нельзя.
        mismatch = (probabilities >= 0.5).astype(int) != observed_labels
        score = np.maximum(score, np.where(mismatch, 2.0, 0.0))
    return score


def reject(score):
    return np.asarray(score) > 1.0


class OnlineCounts:
    """Постоянная память: только счётчики и гистограммы для ROC-AUC."""

    def __init__(self):
        self.normal_n = 0
        self.false_rejects = 0
        self.foreign_n = 0
        self.foreign_rejects = 0
        self.cases = {kind: {"total": 0, "rejected": 0} for kind in KINDS}
        self.hist_normal = np.zeros(HIST_BINS, dtype=np.int64)
        self.hist_foreign = np.zeros(HIST_BINS, dtype=np.int64)

    @staticmethod
    def histogram(scores):
        bins = np.clip(np.floor(np.asarray(scores) * 100).astype(int), 0, HIST_BINS - 1)
        return np.bincount(bins, minlength=HIST_BINS)

    def add_normal(self, scores):
        self.normal_n += len(scores)
        self.false_rejects += int(np.count_nonzero(reject(scores)))
        self.hist_normal += self.histogram(scores)

    def add_foreign(self, kind, scores):
        n = len(scores)
        rejected = int(np.count_nonzero(reject(scores)))
        self.cases[kind]["total"] += n
        self.cases[kind]["rejected"] += rejected
        # Аудит перевёрнутых меток проводится отдельно: ему известна метка,
        # поэтому его нельзя смешивать с ROC-AUC обычных безметочных входов.
        if kind != "label_flip":
            self.foreign_n += n
            self.foreign_rejects += rejected
            self.hist_foreign += self.histogram(scores)

    def summary(self):
        if not self.normal_n or not self.foreign_n:
            raise ValueError("Оценка не содержит данных")
        tp, fp, fn = (
            self.foreign_rejects,
            self.false_rejects,
            self.foreign_n - self.foreign_rejects,
        )
        # AUC по гистограмме фиксированного размера, без списка предсказаний.
        smaller_normal = np.cumsum(self.hist_normal) - self.hist_normal
        wins = np.sum(
            self.hist_foreign * (smaller_normal + self.hist_normal * 0.5), dtype=np.float64
        )
        return {
            "reject_precision": tp / max(tp + fp, 1),
            "reject_recall": tp / max(tp + fn, 1),
            "false_reject_rate": fp / self.normal_n,
            "roc_auc": float(wins / (self.normal_n * self.foreign_n)),
            "normal_n": self.normal_n,
            "foreign_n": self.foreign_n,
            "cases": self.cases,
        }


def evaluate(mode, config, model, stats):
    """Все примеры и проверки обрабатываются по порциям, без накопления test."""
    counts = OnlineCounts()
    global_index = 0
    pooled_std = np.sqrt(np.average(stats["variances"], axis=0, weights=stats["counts"]))
    for x, y, split in Reader(mode, config).rows():
        x_test = x[split == "test"]
        labels = y[split == "test"]
        if not len(labels):
            continue
        n = len(labels)
        counts.add_normal(score_samples(x_test, model, stats, config))
        counts.add_foreign(
            "mean_shift",
            score_samples(x_test + config.mean_shift_std * pooled_std, model, stats, config),
        )
        shifted = x_test.copy()
        selected = np.arange(global_index, global_index + n) % 30
        shifted[np.arange(n), selected] += config.outlier_std * pooled_std[selected]
        counts.add_foreign("outlier", score_samples(shifted, model, stats, config))
        counts.add_foreign("label_flip", score_samples(x_test, model, stats, config, 1 - labels))
        # Профиль P1 числовой, поэтому чужой категориальный признак отвергается схемой.
        invalid = x_test.copy().astype(object)
        invalid[:, 0] = "UNKNOWN_CATEGORY"
        try:
            score_samples(invalid, model, stats, config)
        except ValueError as exc:
            if "UNSUPPORTED_CATEGORY" not in str(exc):
                raise
            counts.add_foreign("unknown_category", np.full(n, 2.0))
        else:
            raise AssertionError("Чужая категория была принята")
        global_index += n
    result = counts.summary()
    if result["reject_recall"] < config.min_foreign_recall:
        raise AssertionError("Полнота отказа ниже объявленного порога")
    if result["false_reject_rate"] > config.max_false_reject_rate:
        raise AssertionError("Ложных отказов больше объявленного порога")
    return result


def memory_profile(fn):
    """RSS памяти процесса, включая NumPy; опрос каждые 5 мс."""
    process = psutil.Process()
    rss_start = process.memory_info().rss
    rss_peak = rss_start
    stop = threading.Event()

    def sample():
        nonlocal rss_peak
        while not stop.wait(0.005):
            rss_peak = max(rss_peak, process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        value = fn()
    finally:
        seconds = time.perf_counter() - started
        rss_peak = max(rss_peak, process.memory_info().rss)
        stop.set()
        monitor.join()
    rss_unit = 1024**2
    return value, {
        "seconds": seconds,
        "rss_start_mb": rss_start / rss_unit,
        "rss_peak_mb": rss_peak / rss_unit,
        "rss_delta_mb": (rss_peak - rss_start) / rss_unit,
    }


def worker(mode, config, output):
    model = load_model(config)

    def fit_eval():
        stats = fit_stats(mode, config)
        values = evaluate(mode, config, model, stats)
        return stats, values

    (stats, metrics), timing = memory_profile(fit_eval)
    payload = {
        "mode": mode,
        "metrics": metrics,
        **timing,
        "counts": stats["counts"].tolist(),
        "means": stats["means"].tolist(),
        "variances": stats["variances"].tolist(),
    }
    Path(output).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def run_worker(mode, config_path):
    """Отдельные процессы для равного сравнения RSS full/chunks."""
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / "result.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--mode",
            mode,
            "--config",
            str(config_path),
            "--output",
            str(output),
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        return json.loads(output.read_text(encoding="utf-8"))


def stream_memory_check(config):
    """Одна и 32 копии CSV; профилирование в независимых процессах."""
    source = (ROOT / config.data_path).resolve()
    with tempfile.TemporaryDirectory() as directory:
        rows = []
        for copies in (1, 32):
            expanded = Path(directory) / f"data_{copies}.csv"
            with expanded.open("wb") as handle:
                for n in range(copies):
                    with source.open("rb") as original:
                        if n:
                            original.readline()  # заголовок включается только один раз
                        for block in iter(lambda: original.read(65536), b""):
                            handle.write(block)
            result_path = Path(directory) / f"reading_{copies}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "stream-worker",
                    "--path",
                    str(expanded),
                    "--output",
                    str(result_path),
                    "--chunk-size",
                    str(config.chunk_size),
                ],
                cwd=ROOT,
                check=True,
            )
            item = json.loads(result_path.read_text(encoding="utf-8"))
            rows.append({"copies": copies, **item})
    growth = rows[1]["rss_peak_mb"] - rows[0]["rss_peak_mb"]
    if rows[1]["max_chunk"] > config.chunk_size or rows[1]["rows"] != 569 * 32:
        raise AssertionError("Потоковый загрузчик нарушил ограничение порций")
    if growth > config.max_stream_rss_growth_mb:
        raise AssertionError(f"Пик RSS вырос больше допуска: {growth:.2f} МиБ")
    return rows, growth


def stream_worker(path, chunk_size, output):
    # Никакой полной загрузки и никакого накопления строк.
    import pandas as pd

    def read():
        rows = max_chunk = 0
        for df in pd.read_csv(path, skiprows=1, header=None, chunksize=chunk_size):
            rows += len(df)
            max_chunk = max(max_chunk, len(df))
        return rows, max_chunk

    (rows, max_chunk), perf = memory_profile(read)
    Path(output).write_text(
        json.dumps({"rows": rows, "max_chunk": max_chunk, **perf}), encoding="utf-8"
    )


def negative_cases(config):
    from pydantic import ValidationError

    bad_configs = [
        ("chunk_size=0", {"chunk_size": 0}),
        ("confidence_threshold=1.1", {"confidence_threshold": 1.1}),
        ("method=unknown", {"method": "unknown"}),
    ]
    lines = []
    for label, change in bad_configs:
        try:
            Config.model_validate(config.model_dump() | change)
        except ValidationError as exc:
            lines.append(f"PASS {label}: {type(exc).__name__}")
        else:
            raise AssertionError("Невалидная конфигурация принята: " + label)
    for name, value in (
        ("nonfinite", np.full((1, 30), np.nan)),
        ("wrong_features", np.zeros((1, 29))),
        ("unknown_category", np.array([["bad"] * 30])),
    ):
        try:
            check_features(value)
        except ValueError as exc:
            lines.append(f"PASS {name}: REJECT: {exc}")
        else:
            raise AssertionError("Неверные признаки приняты: " + name)
    return lines


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def log_mlflow(result, config, npz_path, skip_mlflow=False, run_name=None):
    if skip_mlflow:
        return "NOT_LOGGED_LOCAL_TEST"
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("lab4_variant25")
    with mlflow.start_run(run_name=run_name or "lab4_" + result["mode"]) as run:
        mlflow.log_params(
            {
                "variant": config.variant,
                "mode": result["mode"],
                "chunk_size": config.chunk_size,
                "seed": config.seed,
                "distance_threshold": config.distance_threshold,
                "confidence_threshold": config.confidence_threshold,
                "regularization": config.covariance_regularization,
                "commit": git_commit(),
            }
        )
        mlflow.log_metrics(
            {
                **{name: result["metrics"][name] for name in METRICS},
                "seconds": result["seconds"],
                "rss_peak_mb": result["rss_peak_mb"],
                "rss_delta_mb": result["rss_delta_mb"],
            }
        )
        mlflow.log_artifact(str(npz_path))
        mlflow.log_artifact(str(ROOT / "configs/lab4.yaml"))
        return run.info.run_id


def validate_loaded_params(path, config):
    with np.load(path, allow_pickle=False) as data:
        stats = {"means": data["means"], "variances": data["variances"], "counts": data["counts"]}
        threshold = float(data["distance_threshold"])
    if stats["means"].shape != (2, 30) or stats["variances"].shape != (2, 30):
        raise ValueError("Повреждён файл параметров валидатора")
    if not np.isfinite(stats["means"]).all() or np.min(stats["variances"]) <= 0:
        raise ValueError("Некорректные статистики валидатора")
    if threshold != config.distance_threshold:
        raise ValueError("Не совпадает порог отказа")
    return stats


def run(config_path, skip_mlflow=False):
    config = load_config(config_path)
    OUT.mkdir(parents=True, exist_ok=True)
    data_hash = check_data((ROOT / config.data_path).resolve())
    model_hash = sha256(model_path(config))
    negative = negative_cases(config)
    full = run_worker("full", config_path)
    chunks = run_worker("chunks", config_path)
    repeat = run_worker("chunks", config_path)
    diff_stats = max(
        np.max(np.abs(np.asarray(full[field]) - np.asarray(chunks[field])))
        for field in ("means", "variances")
    )
    if diff_stats > config.stat_tolerance:
        raise AssertionError(f"Статистики full/chunks различаются: {diff_stats}")
    metric_diff = max(abs(full["metrics"][m] - chunks["metrics"][m]) for m in METRICS)
    repro_diff = max(abs(repeat["metrics"][m] - chunks["metrics"][m]) for m in METRICS)
    if max(metric_diff, repro_diff) > config.stat_tolerance:
        raise AssertionError("Метрики двух режимов или повтора не совпадают")
    npz = OUT / "validator_params.npz"
    np.savez(
        npz,
        means=full["means"],
        variances=full["variances"],
        counts=full["counts"],
        distance_threshold=config.distance_threshold,
        confidence_threshold=config.confidence_threshold,
    )
    # Перезагрузка из файла: модель должна повторять решения.
    model = load_model(config)
    loaded = validate_loaded_params(npz, config)
    direct = {"means": np.asarray(full["means"]), "variances": np.asarray(full["variances"])}
    sample = np.zeros((1, 30), dtype=float)
    if not np.allclose(
        score_samples(sample, model, loaded, config),
        score_samples(sample, model, direct, config),
        atol=1e-12,
    ):
        raise AssertionError("Загруженный валидатор изменил предсказания")
    memory, growth = stream_memory_check(config)
    write_csv(
        OUT / "stream_memory_check.csv",
        ["copies", "rows", "max_chunk", "seconds", "rss_start_mb", "rss_peak_mb", "rss_delta_mb"],
        memory,
    )
    for item in (full, chunks):
        item["run_id"] = log_mlflow(item, config, npz, skip_mlflow=skip_mlflow)
    repeat["run_id"] = log_mlflow(
        repeat, config, npz, skip_mlflow=skip_mlflow, run_name="lab4_chunks_repeat"
    )
    write_csv(
        OUT / "validator_metrics.csv",
        ["mode", *METRICS, "rss_peak_mb", "rss_delta_mb", "seconds", "run_id"],
        [
            {
                "mode": it["mode"],
                **{m: it["metrics"][m] for m in METRICS},
                "rss_peak_mb": it["rss_peak_mb"],
                "rss_delta_mb": it["rss_delta_mb"],
                "seconds": it["seconds"],
                "run_id": it["run_id"],
            }
            for it in (full, chunks)
        ],
    )
    detail = ["case,expected,rejected,accepted,verdict"]
    for kind in KINDS:
        row = full["metrics"]["cases"][kind]
        missed = row["total"] - row["rejected"]
        # Label flip может быть незаметен без истинного ответа; все промахи явно фиксируются.
        verdict = "PASS" if not missed else ("LIMITATION" if kind == "label_flip" else "FAIL")
        detail.append(f"{kind},reject,{row['rejected']},{missed},{verdict}")
    (OUT / "validator_negative.log").write_text(
        "\n".join(negative + ["", "TEST_CASES:"] + detail) + "\n", encoding="utf-8"
    )
    (OUT / "reproducibility.log").write_text(
        f"PASS: stats max difference={diff_stats:.12g}; modes metric difference={metric_diff:.12g}; "
        f"repeat chunks max difference={repro_diff:.12g}; tolerance={config.stat_tolerance}; "
        f"MLflow repeat run_id={repeat['run_id']}\n",
        encoding="utf-8",
    )
    result = full["metrics"]
    rows = [
        "# ЛР4. Валидатор входных данных — полный датасет и чанки",
        f"Вариант 25. Автор: {config.author}. Дата: {datetime.now().strftime('%d.%m.%Y')}.",
        f"Коммит кода: `{git_commit()}`. CSV SHA-256: `{data_hash}`.",
        f"Рабочая ML-модель из ЛР2: `{config.model_path}`; SHA-256 `{model_hash}`.",
        "",
        "## Схема и правило отказа",
        "Настройки: `configs/lab4.yaml`, проверяются Pydantic. Датасет: 30 числовых признаков.",
        f"Статистики на train: средние и диагональные ковариации двух классов с "
        f"регуляризацией {config.covariance_regularization}. Для числовой строки вычисляется "
        "минимальное нормализованное расстояние до обучающих классов.",
        f"Отказ при расстоянии > {config.distance_threshold} ИЛИ уверенности модели "
        f"< {config.confidence_threshold}. Пороги заданы до оценки test.",
        "Для помеченных примеров дополнительно проверяется согласованность метки с "
        "предсказанием; для входа без истинной метки такой контроль невозможен.",
        "Разделение train/calibration/test и seed совпадают с ЛР2; обучающая статистика "
        "считается только на train, test используется лишь для проверки.",
        "Режим full загружает весь CSV в память; chunks читает `read_csv(chunksize)` "
        "и хранит только статистики и фиксированные гистограммы ROC-AUC.",
        "",
        "## Сравнение режимов (MLflow)",
        "| Режим | Точность отказа | Полнота отказа | Ложные отказы | ROC-AUC | RSS-пик, МиБ | Время, с | MLflow run_id |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in (full, chunks):
        m = item["metrics"]
        rows.append(
            f"| {item['mode']} | {m['reject_precision']:.4f} | {m['reject_recall']:.4f} | "
            f"{m['false_reject_rate']:.4f} | {m['roc_auc']:.4f} | "
            f"{item['rss_peak_mb']:.2f} | {item['seconds']:.3f} | `{item['run_id']}` |"
        )
    rows += [
        "",
        f"Требования объявлены заранее: recall >= {config.min_foreign_recall:.2f}; "
        f"false_reject_rate <= {config.max_false_reject_rate:.2f}.",
        f"Статистики full/chunks: макс. разница {diff_stats:.3g}; метрики: {metric_diff:.3g}; "
        f"повтор chunks: {repro_diff:.3g} (`reproducibility.log`).",
        f"Повтор chunks зарегистрирован в MLflow: `{repeat['run_id']}`.",
        "ROC-AUC оценена по фиксированной гистограмме (500 корзин) для "
        "безметочных входов. Аудит переворота меток учитывается отдельно, поскольку "
        "использует наблюдаемую метку.",
        "RSS всего процесса измерена через psutil в независимых Python-процессах, "
        "а не через tracemalloc. MLflow не входит в этот интервал.",
        f"Потоковое чтение при росте датасета в 32 раза: рост пика RSS {growth:.2f} МиБ "
        f"(допуск ≤ {config.max_stream_rss_growth_mb} МиБ); "
        f"макс. чанк {max(it['max_chunk'] for it in memory)} строк (`stream_memory_check.csv`).",
        "",
        "## Чужеродные примеры и негативные проверки",
        "Сдвиг среднего, сильные выбросы, чужая категория, переворот метки. "
        "Подробная таблица отказов — `validator_negative.log`.",
    ]
    for kind in KINDS:
        c = result["cases"][kind]
        rows.append(
            f"- {kind}: отклонено {c['rejected']} из {c['total']} (run_id `{full['run_id']}`)."
        )
    rows += [
        "Переворот меток проверяется только при наличии наблюдаемой метки. Возможны "
        "необнаруженные перевороты при ошибочном предсказании модели; они отражены в логе, "
        "не скрываются. На неизвестных метках гарантировать 100% детекцию нельзя.",
        "Чужие категории в числовом профиле P1 отклоняются как невалидный тип, "
        "в числовые признаки не подмешиваются фиктивные категории.",
        "Три невалидные конфигурации отклонены Pydantic; неверные формы/типы и NaN "
        "отклонены проверкой признаков.",
        "",
        "## Сохранение модели и выводы",
        f"`validator_params.npz` SHA-256 `{sha256(npz)}`; файл загружен, "
        "предсказания повторены (`python lab4.py verify`).",
        "1. Статистики train в full/chunks согласованы, тест не использовался при обучении.",
        "2. Получены метрики, время и RSS-память двух режимов; численные значения "
        "связаны с MLflow run_id в таблице.",
        "3. Пороги и ошибки негативного контроля сохранены вместе с повторным запуском.",
        "Запуск: `python lab4.py run`; проверка: `python lab4.py verify`. ",
    ]
    (OUT / "lab4_report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"PASS full: recall={full['metrics']['reject_recall']:.4f}; "
        f"false_reject={full['metrics']['false_reject_rate']:.4f}; "
        f"RSS={full['rss_peak_mb']:.2f} MiB; MLflow={full['run_id']}"
    )
    print(
        f"PASS chunks: recall={chunks['metrics']['reject_recall']:.4f}; "
        f"false_reject={chunks['metrics']['false_reject_rate']:.4f}; "
        f"RSS={chunks['rss_peak_mb']:.2f} MiB; MLflow={chunks['run_id']}"
    )
    print(
        f"PASS stats diff={diff_stats:.3g}; repeat diff={repro_diff:.3g}; "
        f"stream 32x growth={growth:.2f} MiB"
    )
    print(f"PASS: {OUT}")


def verify(config):
    path = OUT / "validator_params.npz"
    report = (OUT / "lab4_report.md").read_text(encoding="utf-8")
    digest = sha256(path)
    if digest not in report:
        raise AssertionError("Хеш валидатора не совпадает с отчётом")
    stats = validate_loaded_params(path, config)
    model = load_model(config)
    scores = []
    for x, _, part in Reader("chunks", config).rows():
        if (part == "test").any():
            scores.extend(score_samples(x[part == "test"], model, stats, config)[:2].tolist())
            break
    if not scores or not np.isfinite(scores).all():
        raise AssertionError("Не удалось воспроизвести оценки из файла")
    print(f"PASS validator_params.npz: SHA-256 {digest}; score={scores[0]:.6f}")
    print(f"PASS source data: {check_data((ROOT / config.data_path).resolve())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify", "worker", "stream-worker"))
    parser.add_argument("--config", default=str(ROOT / "configs/lab4.yaml"))
    parser.add_argument("--no-mlflow", action="store_true", help="Пробный запуск без MLflow")
    parser.add_argument("--mode", choices=("full", "chunks"))
    parser.add_argument("--output")
    parser.add_argument("--path")
    parser.add_argument("--chunk-size", type=int)
    args = parser.parse_args()
    if args.command == "stream-worker":
        stream_worker(args.path, args.chunk_size, args.output)
    elif args.command == "worker":
        worker(args.mode, load_config(args.config), args.output)
    else:
        config = load_config(args.config)
        if args.command == "run":
            run(Path(args.config), skip_mlflow=args.no_mlflow)
        else:
            verify(config)


if __name__ == "__main__":
    main()
