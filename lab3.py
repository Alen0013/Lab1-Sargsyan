"""ЛР3, вариант 25: PyTorch MLP, полный датасет и потоковые чанки."""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from lab2 import OnlineMetrics

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB3"
EXPECTED_DATA_SHA256 = "fed3eb72d0575ef6192293f5093c6e801b1476b577d0386bf4455504522172ed"
METRICS = ("accuracy", "recall_malignant", "brier", "ece", "log_loss")


class Config(BaseModel):
    """Pydantic запрещает некорректные и неизвестные настройки."""

    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    data_path: str = Field(min_length=1)
    seed: int = Field(ge=0)
    batch_size: int = Field(ge=2, le=512)
    chunk_size: int = Field(ge=2, le=4096)
    hidden1: int = Field(ge=4, le=512)
    hidden2: int = Field(ge=2, le=256)
    max_epochs: int = Field(ge=2, le=100)
    patience: int = Field(ge=1, le=50)
    min_delta: float = Field(ge=0, lt=1)
    learning_rate: float = Field(gt=0, le=1)
    weight_decay: float = Field(ge=0, le=1)
    val_fraction: float = Field(gt=0, lt=0.5)
    test_fraction: float = Field(gt=0, lt=0.5)
    calibration_fraction: float = Field(gt=0, lt=0.5)
    bootstrap_samples: int = Field(ge=50, le=2000)
    repro_tolerance: float = Field(ge=0, le=0.005)
    bins: int = Field(ge=2, le=50)

    @model_validator(mode="after")
    def valid_splits(self):
        if self.test_fraction + self.calibration_fraction >= 0.8:
            raise ValueError("Для обучения должно оставаться не менее 20% данных")
        if not self.author.strip():
            raise ValueError("Не указан автор")
        return self


def load_config(path=ROOT / "configs/lab3.yaml"):
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def data_path(config):
    path = (ROOT / config.data_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Нет исходного файла: {path}")
    return path


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_data(config):
    digest = sha256(data_path(config))
    if digest != EXPECTED_DATA_SHA256:
        raise ValueError(f"DATA_HASH_MISMATCH: {digest}")
    return digest


def git_commit():
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unversioned"


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class Reader:
    """full читает всё в память; chunks никогда не создаёт полного DataFrame."""

    def __init__(self, mode, config):
        if mode not in ("full", "chunks"):
            raise ValueError(f"Неизвестный режим: {mode}")
        self.mode = mode
        self.config = config
        self.path = data_path(config)
        self.full = pd.read_csv(self.path, skiprows=1, header=None) if mode == "full" else None

    def frames(self):
        frames = (
            [self.full]
            if self.full is not None
            else pd.read_csv(self.path, skiprows=1, header=None, chunksize=self.config.chunk_size)
        )
        split_rng = np.random.default_rng(self.config.seed)
        val_rng = np.random.default_rng(self.config.seed + 1)
        train_limit = 1 - self.config.test_fraction - self.config.calibration_fraction
        calib_limit = 1 - self.config.test_fraction
        for frame in frames:
            x = frame.iloc[:, :-1].to_numpy(dtype=np.float64)
            if x.shape[1] != 30 or not np.isfinite(x).all():
                raise ValueError("Ожидаются 30 конечных числовых признаков")
            raw_y = frame.iloc[:, -1].to_numpy(dtype=int)
            if not np.isin(raw_y, [0, 1]).all():
                raise ValueError("Неверные классы")
            y = (raw_y == 0).astype(np.float32)  # 1 — malignant
            choice = split_rng.random(len(y))  # та же test/cal схема, что в ЛР2
            val_choice = val_rng.random(len(y))
            kind = np.full(len(y), "test", dtype="<U5")
            kind[choice < calib_limit] = "cal"
            in_train = choice < train_limit
            kind[in_train] = "train"
            kind[in_train & (val_choice < self.config.val_fraction)] = "val"
            yield x, y, kind

    def loader(self, part, mean, scale):
        if self.full is None:
            dataset = StreamSamples(self.config, part, mean, scale)
        else:
            all_x, all_y, kinds = next(self.frames())
            mask = kinds == part
            x = normalize(all_x[mask], mean, scale)
            y = all_y[mask].copy()
            dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=0)


def normalize(x, mean, scale):
    return ((x - mean) / scale).astype(np.float32)


class StreamSamples(IterableDataset):
    """DataLoader получает строки с диска; в памяти максимум текущий CSV-чанк."""

    def __init__(self, config, part, mean, scale):
        super().__init__()
        self.config = config
        self.part = part
        self.mean = mean
        self.scale = scale

    def __iter__(self):
        reader = Reader("chunks", self.config)
        for x, y, kind in reader.frames():
            mask = kind == self.part
            part_x = normalize(x[mask], self.mean, self.scale)
            for sample, label in zip(part_x, y[mask]):
                yield torch.from_numpy(sample.copy()), torch.tensor(label, dtype=torch.float32)


def fit_scaler(reader):
    scaler = StandardScaler()
    counts = {name: 0 for name in ("train", "val", "cal", "test")}
    for x, _, kind in reader.frames():
        for name in counts:
            counts[name] += int(np.count_nonzero(kind == name))
        if (kind == "train").any():
            scaler.partial_fit(x[kind == "train"])
    if min(counts.values()) == 0:
        raise ValueError(f"Недостаточно данных в разделении: {counts}")
    return scaler, counts


class MLP(nn.Module):
    def __init__(self, hidden1=64, hidden2=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(30, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def epoch_pass(model, loader, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    total_loss = total_correct = total = 0
    for x, y in loader:
        if optimizer is not None:
            optimizer.zero_grad()
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(y)
        total_correct += ((logits >= 0) == (y >= 0.5)).sum().item()
        total += len(y)
    if total == 0:
        raise ValueError("Пустая выборка при обучении")
    return total_loss / total, total_correct / total


def fit_model(reader, config, init_seed=None):
    set_seed(config.seed if init_seed is None else init_seed)
    scaler, counts = fit_scaler(reader)
    mean, scale = scaler.mean_, scaler.scale_
    model = MLP(config.hidden1, config.hidden2)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    best_state = None
    waited = 0
    curves = []
    for epoch in range(1, config.max_epochs + 1):
        train_loss, train_accuracy = epoch_pass(
            model, reader.loader("train", mean, scale), loss_fn, optimizer
        )
        val_loss, val_accuracy = epoch_pass(model, reader.loader("val", mean, scale), loss_fn)
        curves.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_accuracy,
                "val_accuracy": val_accuracy,
            }
        )
        if val_loss < best_loss - config.min_delta:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            waited = 0
        else:
            waited += 1
            if waited >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, curves, counts


@torch.no_grad()
def fit_temperature(model, reader, scaler):
    """Температуру выбираем только по calibration; test не используется."""
    temperatures = np.geomspace(0.5, 6, 48)
    losses = np.zeros(len(temperatures), dtype=np.float64)
    count = 0
    for x, y in reader.loader("cal", scaler.mean_, scaler.scale_):
        logits = model(x).numpy().astype(np.float64)
        scaled = logits[:, None] / temperatures[None, :]
        label = y.numpy().astype(np.float64)[:, None]
        losses += (np.logaddexp(0, scaled) - label * scaled).sum(axis=0)
        count += len(y)
    if count == 0:
        raise ValueError("Пустая часть calibration")
    idx = int(np.argmin(losses))
    return float(temperatures[idx]), float(losses[idx] / count)


@torch.no_grad()
def evaluate(model, reader, scaler, temperature, config):
    scorer = OnlineMetrics(config)  # тот же потоковый бутстрэп и ECE, что в ЛР2
    rng = np.random.default_rng(config.seed + 505)
    first_probs = []  # только первые 8 чисел для негативного контроля/чекпоинта
    for x, y in reader.loader("test", scaler.mean_, scaler.scale_):
        p = torch.sigmoid(model(x) / temperature).numpy().astype(np.float64)
        labels = y.numpy().astype(int)
        weights = rng.poisson(1, (len(y), config.bootstrap_samples)).astype(np.float64)
        scorer.add(labels, p, weights)
        if len(first_probs) < 8:
            first_probs.extend(p[: 8 - len(first_probs)].tolist())
    return scorer.summary(), scorer.n, first_probs


def measure(mode, config, init_seed=None):
    """Обучение и метрики. Измерение RSS выполняется отдельно, в свежем процессе."""
    start = time.perf_counter()
    reader = Reader(mode, config)
    model, scaler, curves, counts = fit_model(reader, config, init_seed)
    temperature, cal_loss = fit_temperature(model, reader, scaler)
    metrics, n_test, first_probs = evaluate(model, reader, scaler, temperature, config)
    elapsed = time.perf_counter() - start
    return {
        "mode": mode,
        "init_seed": config.seed if init_seed is None else init_seed,
        "metrics": metrics,
        "seconds": elapsed,
        "temperature": temperature,
        "cal_loss": cal_loss,
        "curves": curves,
        "counts": counts,
        "test_n": n_test,
        "first_probs": first_probs,
        "model": model,
        "scaler": scaler,
        "run_id": None,
    }


def sample_process_rss(operation):
    """RSS процесса, включая память NumPy/PyTorch; опрос каждые ~5 мс."""
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    values = [baseline]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.005):
            values.append(process.memory_info().rss)

    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    try:
        result = operation()
    finally:
        stop.set()
        worker.join(timeout=2)
        values.append(process.memory_info().rss)
    peak = max(values)
    return result, {
        "rss_start_mb": baseline / 1048576,
        "rss_peak_mb": peak / 1048576,
        "rss_delta_mb": (peak - baseline) / 1048576,
        "sampling_ms": 5,
    }


def isolated_profile(mode, config):
    """Бенчмарк одной модели в новом Python-процессе, без накопления памяти от другого режима."""
    raw, mem = sample_process_rss(lambda: measure(mode, config))
    return {
        "mode": mode,
        "seconds": raw["seconds"],
        "epochs": len(raw["curves"]),
        "brier": raw["metrics"]["brier"]["value"],
        **mem,
    }


def isolated_stream_profile(path, config):
    """Измеряем RSS только потокового чтения, с отдельным чистым процессом."""
    local = config.model_copy(update={"data_path": str(path)})

    def read_rows():
        count = maximum = 0
        for x, _, _ in Reader("chunks", local).frames():
            count += len(x)
            maximum = max(maximum, len(x))
        return {"rows": count, "max_chunk": maximum}

    start = time.perf_counter()
    counted, mem = sample_process_rss(read_rows)
    return {**counted, **mem, "seconds": time.perf_counter() - start}


def run_isolated_worker(command, argument):
    """Запускаем замер на одинаковой среде в новом процессе, вывод только в JSON."""
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "lab3.py"), command, str(argument)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Ошибка замера RSS ({argument}):\n{completed.stderr[-2500:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


def rss_memory_compare(config, results):
    """Одинаковая версия кода/seed и два независимых процесса для full и chunks."""
    samples = {}
    for result in results:
        row = run_isolated_worker("_profile", result["mode"])
        if abs(row["brier"] - result["metrics"]["brier"]["value"]) > 1e-8:
            raise AssertionError("Бенчмарк памяти дал другие метрики; сравнение недействительно")
        result.update({k: row[k] for k in ("rss_start_mb", "rss_peak_mb", "rss_delta_mb")})
        result["profile_seconds"] = row["seconds"]
        samples[result["mode"]] = row
    return samples


def save_checkpoint(result, path, config):
    payload = {
        "state_dict": result["model"].state_dict(),
        "mean": torch.as_tensor(result["scaler"].mean_.copy(), dtype=torch.float64),
        "scale": torch.as_tensor(result["scaler"].scale_.copy(), dtype=torch.float64),
        "temperature": result["temperature"],
        "hidden1": config.hidden1,
        "hidden2": config.hidden2,
        "seed": config.seed,
    }
    torch.save(payload, path)
    return sha256(path)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP(payload["hidden1"], payload["hidden2"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["mean"].numpy(), payload["scale"].numpy(), payload["temperature"]


def verify_checkpoint(result, path):
    model, mean, scale, temperature = load_checkpoint(path)
    test = Reader(result["mode"], load_config())
    repeated = []
    with torch.no_grad():
        for x, _ in test.loader("test", mean, scale):
            repeated.extend(torch.sigmoid(model(x) / temperature).tolist())
            if len(repeated) >= 8:
                break
    difference = max(abs(a - b) for a, b in zip(result["first_probs"], repeated))
    if difference > 1e-6:
        raise AssertionError(f"Чекпоинт изменил предсказания: {difference}")
    return difference


@torch.no_grad()
def device_parity(result, config):
    if not torch.cuda.is_available():
        return {"device": "CUDA недоступна", "n": 0, "max_diff": None, "status": "NOT_TESTED"}
    model = result["model"]
    gpu_model = deepcopy(model).cuda().eval()
    reader = Reader("chunks", config)
    max_diff = 0.0
    n = 0
    for x, _ in reader.loader("test", result["scaler"].mean_, result["scaler"].scale_):
        cpu = torch.sigmoid(model(x) / result["temperature"])
        cuda = torch.sigmoid(gpu_model(x.cuda()) / result["temperature"]).cpu()
        max_diff = max(max_diff, float(torch.max(torch.abs(cpu - cuda))))
        n += len(x)
    status = "PASS" if max_diff <= 1e-5 else "FAIL"
    if status != "PASS":
        raise AssertionError(f"CPU/CUDA паритет нарушен: {max_diff} > 1e-5")
    return {"device": torch.cuda.get_device_name(0), "n": n, "max_diff": max_diff, "status": status}


def stream_memory_check(config):
    """1x и 32x CSV: RSS потокового чтения в изолированных процессах."""
    path = data_path(config)
    with path.open("r", encoding="utf-8") as source:
        header = source.readline()
        body = source.read()
    if not header or not body:
        raise ValueError("Неожиданный формат CSV")
    measured = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for copies in (1, 32):
            destination = Path(temp_dir) / f"breast_x{copies}.csv"
            with destination.open("w", encoding="utf-8") as out:
                out.write(header)
                for _ in range(copies):
                    out.write(body)
            row = run_isolated_worker("_stream_profile", destination)
            row["copies"] = copies
            if row["rows"] != 569 * copies:
                raise AssertionError("Ошибочное количество потоковых строк")
            measured.append(row)
    growth_mb = measured[1]["rss_peak_mb"] - measured[0]["rss_peak_mb"]
    if growth_mb > 8.0 or measured[1]["max_chunk"] > config.chunk_size:
        raise AssertionError(f"Потоковая RSS растёт при увеличении файла: {growth_mb:.2f} МиБ")
    return measured, growth_mb


def checkpoint_device_parity(config, strict_cuda=False):
    """Те же сохранённые веса и входные float32: CPU и CUDA, обе модели, все test-строки."""
    files = ("dl_model.pt", "dl_model_chunks.pt")
    rows = []
    if not torch.cuda.is_available() and strict_cuda:
        raise RuntimeError(
            "CUDA не найдена. Запустите python lab3.py parity на машине с NVIDIA GPU "
            "или в Google Colab с runtime GPU. NOT_TESTED не считается проверкой."
        )
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for filename in files:
        path = OUT / filename
        model_hash = sha256(path)
        if not torch.cuda.is_available():
            rows.append(
                {
                    "model": filename,
                    "checkpoint_sha256": model_hash,
                    "device": "CUDA недоступна",
                    "n": 0,
                    "max_diff": "",
                    "tolerance": 1e-5,
                    "status": "NOT_TESTED",
                    "torch_version": str(torch.__version__),
                }
            )
            continue
        cpu_model, mean, scale, temperature = load_checkpoint(path)
        gpu_model = deepcopy(cpu_model).to("cuda:0").eval()
        count, largest = 0, 0.0
        loader = Reader("chunks", config).loader("test", mean, scale)
        with torch.inference_mode():
            for x, _ in loader:
                cpu = torch.sigmoid(cpu_model(x) / temperature)
                cuda = torch.sigmoid(gpu_model(x.to("cuda:0")) / temperature).cpu()
                largest = max(largest, float((cpu - cuda).abs().max().item()))
                count += len(x)
        row = {
            "model": filename,
            "checkpoint_sha256": model_hash,
            "device": torch.cuda.get_device_name(0),
            "n": count,
            "max_diff": largest,
            "tolerance": 1e-5,
            "status": "PASS" if largest <= 1e-5 else "FAIL",
            "torch_version": str(torch.__version__),
        }
        rows.append(row)
        if row["status"] != "PASS":
            raise AssertionError(f"CPU/CUDA паритет {filename}: {largest} > 1e-5")
    return rows


def parity_report_line(rows):
    if all(row["status"] == "PASS" for row in rows):
        details = "; ".join(
            f"{row['model']}: n={row['n']}, max|CPU-CUDA|={float(row['max_diff']):.8g}"
            for row in rows
        )
        return (
            f"Паритет CPU/CUDA: **PASS** (порог 1e-5; {details}). "
            f"GPU: {rows[0]['device']}; PyTorch: {rows[0]['torch_version']}. "
            "Одинаковые веса чекпоинтов и float32-входы, sigmoid после температуры. "
            "Источники: `device_parity.csv`, `lab3.py parity`."
        )
    return (
        "Паритет CPU/CUDA: **NOT_TESTED** — CUDA недоступна на машине замера. "
        "Это не выполненная проверка. Нужен запуск `python lab3.py parity` на NVIDIA GPU "
        "с теми же чекпоинтами; источник `device_parity.csv`."
    )


def write_parity_evidence(rows):
    columns = [
        "model",
        "checkpoint_sha256",
        "device",
        "n",
        "max_diff",
        "tolerance",
        "status",
        "torch_version",
    ]
    save_csv(OUT / "device_parity.csv", rows, columns)
    report_path = OUT / "lab3_report.md"
    if report_path.is_file():
        content = report_path.read_text(encoding="utf-8")
        lines = content.splitlines()
        found = [i for i, line in enumerate(lines) if line.startswith("Паритет CPU/CUDA:")]
        if len(found) != 1:
            raise ValueError("Не найдена строка паритета в отчёте; сначала запустите lab3.py run")
        lines[found[0]] = parity_report_line(rows)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def negative_configs(config):
    errors = (
        ("batch_size=0", {"batch_size": 0}),
        ("seed=-1", {"seed": -1}),
        ("hidden1=0", {"hidden1": 0}),
    )
    lines = []
    for label, patch in errors:
        try:
            Config.model_validate(config.model_dump() | patch)
        except Exception as exc:
            lines.append(f"PASS: {label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
        else:
            raise AssertionError(f"Неверная конфигурация принята: {label}")
    return lines


def log_mlflow(result, config, label, artifacts, skip=False):
    if skip:
        return "NOT_LOGGED_LOCAL_TEST"
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Установите mlflow: python -m pip install -r requirements.txt") from exc
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("lab3_variant25")
    with mlflow.start_run(run_name=label) as run:
        mlflow.log_params(
            {
                "variant": config.variant,
                "mode": result["mode"],
                "seed": config.seed,
                "init_seed": result["init_seed"],
                "batch_size": config.batch_size,
                "chunk_size": config.chunk_size,
                "epochs": config.max_epochs,
                "patience": config.patience,
                "hidden1": config.hidden1,
                "hidden2": config.hidden2,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "data_sha256": EXPECTED_DATA_SHA256,
                "commit": git_commit(),
            }
        )
        scalars = {metric: values["value"] for metric, values in result["metrics"].items()}
        scalars.update(
            {
                "seconds": result["seconds"],
                "temperature": result["temperature"],
                "best_val_loss": min(row["val_loss"] for row in result["curves"]),
            }
        )
        # Только full/chunks профилируются по RSS. Повтор и негативный запуск
        # используют те же метрики, но отдельного RSS-замера у них нет.
        rss_fields = ("rss_peak_mb", "rss_delta_mb")
        if any(field in result for field in rss_fields):
            if not all(field in result for field in rss_fields):
                raise ValueError("Неполный RSS-замер: требуется peak и delta")
            scalars.update({field: result[field] for field in rss_fields})
        mlflow.log_metrics(scalars)
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))
        return run.info.run_id


def save_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def ml2_comparison():
    path = ROOT / "reports/LAB2/ml_metrics.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    records = table[(table["mode"] == "full") & (table["model"] == "calibrated")]
    return {str(row.metric): float(row.value) for row in records.itertuples()}


def write_outputs(
    results,
    config,
    hashes,
    data_hash,
    reproducibility,
    negative,
    parity,
    memory_detail,
    memory_growth,
):
    full, chunks = results
    curves = [{"mode": result["mode"], **row} for result in results for row in result["curves"]]
    save_csv(
        OUT / "training_history.csv",
        curves,
        ["mode", "epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"],
    )
    for result in results:
        plt.plot(
            [item["epoch"] for item in result["curves"]],
            [item["train_loss"] for item in result["curves"]],
            label=f"{result['mode']}: train",
        )
        plt.plot(
            [item["epoch"] for item in result["curves"]],
            [item["val_loss"] for item in result["curves"]],
            linestyle="--",
            label=f"{result['mode']}: val",
        )
    plt.xlabel("Эпоха")
    plt.ylabel("BCE (логистическая потеря)")
    plt.title("ЛР3: кривые обучения")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "training_curves.png", dpi=140)
    plt.close()

    rows = [
        {"mode": result["mode"], "metric": metric, **values, "run_id": result["run_id"]}
        for result in results
        for metric, values in result["metrics"].items()
    ]
    save_csv(OUT / "dl_metrics.csv", rows, ["mode", "metric", "value", "low", "high", "run_id"])
    memory_rows = [
        {
            "mode": result["mode"],
            "seconds": result["seconds"],
            "rss_start_mb": result["rss_start_mb"],
            "rss_peak_mb": result["rss_peak_mb"],
            "rss_delta_mb": result["rss_delta_mb"],
            "profile_seconds": result["profile_seconds"],
            "epochs": len(result["curves"]),
            "run_id": result["run_id"],
        }
        for result in results
    ]
    save_csv(
        OUT / "memory_compare.csv",
        memory_rows,
        [
            "mode",
            "seconds",
            "rss_start_mb",
            "rss_peak_mb",
            "rss_delta_mb",
            "profile_seconds",
            "epochs",
            "run_id",
        ],
    )
    save_csv(
        OUT / "stream_memory_check.csv",
        memory_detail,
        [
            "rows",
            "max_chunk",
            "rss_start_mb",
            "rss_peak_mb",
            "rss_delta_mb",
            "sampling_ms",
            "seconds",
            "copies",
        ],
    )
    write_parity_evidence(parity)
    (OUT / "reproducibility.log").write_text(reproducibility, encoding="utf-8")
    (OUT / "dl_negative.log").write_text("\n".join(negative) + "\n", encoding="utf-8")

    def interval(metric):
        return f"{metric['value']:.5f} [{metric['low']:.5f}; {metric['high']:.5f}]"

    model = full["model"]
    num_params = sum(p.numel() for p in model.parameters())
    lines = [
        "# Лабораторная работа 3 — DL-пайплайн: полный датасет и чанки",
        "",
        f"Вариант: **25 — калибровка уверенности**. Автор: {config.author}.",
        f"Дата: {datetime.now().strftime('%d.%m.%Y')}. Коммит кода: `{git_commit()}`.",
        f"Данные: `{config.data_path}`, SHA-256 `{data_hash}`.",
        "",
        "## Модель, настройки и разбиение",
        f"PyTorch MLP **30 → {config.hidden1} → {config.hidden2} → 1** "
        f"(ReLU, {num_params} обучаемых параметров), BCEWithLogitsLoss, Adam.",
        f"Конфигурация `configs/lab3.yaml` проверяется Pydantic. seed={config.seed}, "
        f"batch_size={config.batch_size}, chunk_size={config.chunk_size}, "
        f"max_epochs={config.max_epochs}, patience={config.patience}, "
        f"lr={config.learning_rate}, weight_decay={config.weight_decay}; "
        f"PyTorch {torch.__version__}, устройство обучения CPU.",
        "Стандартное масштабирование обучается только на train; val выделяется из train "
        "для ранней остановки. Калибровка температуры на calibration, test — только для итоговой оценки.",
        "Тестовая часть совпадает с ЛР2: одинаковые данные, seed и правило разделения. "
        "Гиперпараметры фиксированы заранее, подбора по test нет. "
        f"Режим повторяемости объявлен до оценки: допуск {config.repro_tolerance} для метрик.",
        "Полный режим хранит CSV в памяти; chunks использует IterableDataset/DataLoader "
        "с pandas.read_csv(chunksize), без полной загрузки датасета.",
        "Температура выбирается на calibration минимизацией log loss по фиксированной сетке, "
        "тест не участвует. Положительный класс — malignant (1).",
        "",
        "## Сравнение режимов (95% бутстрэп-интервалы)",
        "| Режим | Test n | Accuracy [95% ДИ] | Brier [95% ДИ] | ECE [95% ДИ] | "
        "Recall malignant [95% ДИ] | RSS-пик, МиБ | ΔRSS, МиБ | Время, с | MLflow run_id |",
        "|---|---:|---|---|---|---|---:|---:|---:|---|",
    ]
    for result in results:
        m = result["metrics"]
        lines.append(
            f"| {result['mode']} | {result['test_n']} | {interval(m['accuracy'])} | "
            f"{interval(m['brier'])} | {interval(m['ece'])} | "
            f"{interval(m['recall_malignant'])} | {result['rss_peak_mb']:.2f} | "
            f"{result['rss_delta_mb']:.2f} | "
            f"{result['seconds']:.3f} | `{result['run_id']}` |"
        )
    lines += [
        "",
        "Все метрики, в том числе log_loss, и их 95% интервалы приведены в `dl_metrics.csv`; "
        f"бутстрэп: {config.bootstrap_samples} повторов, фиксированное зерно.",
        "Память: RSS всего процесса, включая NumPy/PyTorch, через `psutil`, "
        "опрос каждые 5 мс в отдельных свежих Python-процессах после прогрева; "
        "RSS-пик и рост от старта приведены в `memory_compare.csv`. "
        "Время: `perf_counter` обучения без MLflow; время отдельного профиля "
        "также есть в `memory_compare.csv`. Эти результаты CPU-замера, не GPU VRAM.",
        f"При увеличении CSV в 32 раза RSS-пик потокового чтения изменился на "
        f"{memory_growth:+.3f} МиБ, максимальная порция "
        f"{max(item['max_chunk'] for item in memory_detail)} строк (`stream_memory_check.csv`).",
        "",
        "## Кривые обучения и ранняя остановка",
        "![Кривые потерь на train и val](training_curves.png)",
        "Числа по эпохам находятся в `training_history.csv`. "
        "Для каждой эпохи записаны train/val loss и accuracy.",
        f"Режим full: {len(full['curves'])} эпох, минимальный val loss "
        f"{min(row['val_loss'] for row in full['curves']):.5f}, "
        f"температура {full['temperature']:.4f} (MLflow `{full['run_id']}`).",
        f"Режим chunks: {len(chunks['curves'])} эпох, минимальный val loss "
        f"{min(row['val_loss'] for row in chunks['curves']):.5f}, "
        f"температура {chunks['temperature']:.4f} (MLflow `{chunks['run_id']}`).",
        "",
        "## Воспроизводимость, паритет, негативные проверки",
        f"Режим совпадения: **допуск {config.repro_tolerance}** для ключевых метрик при двух запусках chunks "
        "с одинаковым seed. Проверка: `reproducibility.log`.",
        f"{reproducibility.strip()}",
        parity_report_line(parity),
        "`dl_negative.log`: неправильные настройки отвергнуты Pydantic, "
        "а обучение с другой случайной инициализацией даёт различающиеся предсказания. "
        "Тест потокового загрузчика проверяет ограничение размера порции.",
        "",
        "## Модель и сравнение с ЛР2",
        f"Модель `dl_model.pt`, SHA-256 `{hashes['full']}`; "
        f"модель chunks `dl_model_chunks.pt`, SHA-256 `{hashes['chunks']}`.",
        "Чекпоинты содержат веса, параметры масштабирования и температуру. "
        "Загрузка и повторное предсказание проверены (`python lab3.py verify`).",
    ]
    ml2 = ml2_comparison()
    if ml2:
        lines += [
            "",
            "| Метрика | ML из ЛР2 (full calibrated) | DL из ЛР3 (full) |",
            "|---|---:|---:|",
        ]
        for metric in ("accuracy", "brier", "ece", "recall_malignant"):
            if metric in ml2:
                lines.append(
                    f"| {metric} | {ml2[metric]:.6f} | {full['metrics'][metric]['value']:.6f} |"
                )
        lines.append("Числа ЛР2 взяты из `reports/LAB2/ml_metrics.csv`, ЛР3 — из `dl_metrics.csv`.")
    else:
        lines.append("Файл ЛР2 `ml_metrics.csv` отсутствует: сравнение не выполнялось.")
    lines += [
        "",
        "## Выводы",
        "1. Выполнены 2 режима DL-обучения, run_id в `dl_metrics.csv`.",
        f"2. Разность Brier full/chunks равна "
        f"{abs(full['metrics']['brier']['value'] - chunks['metrics']['brier']['value']):.6g} "
        "(`dl_metrics.csv`).",
        f"3. Модель содержит {num_params} параметров (`lab3.py`, `dl_model.pt`).",
        "4. Проверены 3 невалидные конфигурации (`dl_negative.log`).",
        f"5. Совпадение повторных прогонов в допуске {config.repro_tolerance} подтверждено "
        "(`reproducibility.log`).",
        "",
        "Команда запуска: `python lab3.py run`. Тесты: `python -m pytest -q`. "
        "Прогоны MLflow регистрируются в локальном `mlruns/` (не публикуется в Git).",
    ]
    (OUT / "lab3_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def warmup_torch():
    """Первый вызов Adam импортирует много модулей: не включаем это в бенчмарк."""
    set_seed(0)
    model = MLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = model(torch.zeros(2, 30)).square().mean()
    loss.backward()
    optimizer.step()


def run(config, skip_mlflow=False):
    OUT.mkdir(parents=True, exist_ok=True)
    data_hash = verify_data(config)
    warmup_torch()
    negative = negative_configs(config)
    full = measure("full", config)
    chunks = measure("chunks", config)
    repeated = measure("chunks", config)
    delta = max(
        abs(chunks["metrics"][metric]["value"] - repeated["metrics"][metric]["value"])
        for metric in METRICS
    )
    if delta > config.repro_tolerance:
        raise AssertionError(f"Повтор chunks не совпал в допуске {config.repro_tolerance}: {delta}")
    changed_init = measure("full", config, init_seed=config.seed + 1)
    different = max(abs(a - b) for a, b in zip(full["first_probs"], changed_init["first_probs"]))
    if different <= 1e-8:
        raise AssertionError("Разные случайные инициализации дали одинаковый результат")
    negative.append(
        f"PASS: seed {config.seed} vs {config.seed + 1}: max prediction difference {different:.8g}"
    )
    rss_memory_compare(config, (full, chunks))
    memory_detail, memory_growth = stream_memory_check(config)
    hashes = {
        "full": save_checkpoint(full, OUT / "dl_model.pt", config),
        "chunks": save_checkpoint(chunks, OUT / "dl_model_chunks.pt", config),
    }
    for mode, result in (("full", full), ("chunks", chunks)):
        verify_checkpoint(result, OUT / f"dl_model{'_chunks' if mode == 'chunks' else ''}.pt")
    parity = checkpoint_device_parity(config)
    repeated_text = (
        f"Repeat chunks seed={config.seed}: PASS; "
        f"max key metric delta={delta:.9g} (tolerance {config.repro_tolerance}).\n"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reproducibility.log").write_text(repeated_text, encoding="utf-8")
    (OUT / "dl_negative.log").write_text("\n".join(negative) + "\n", encoding="utf-8")
    write_parity_evidence(parity)
    for result, label, artifacts in (
        (full, "lab3_full", [OUT / "dl_model.pt", ROOT / "configs/lab3.yaml"]),
        (chunks, "lab3_chunks", [OUT / "dl_model_chunks.pt", ROOT / "configs/lab3.yaml"]),
        (repeated, "lab3_chunks_repeat", [OUT / "reproducibility.log"]),
        (changed_init, "lab3_unfixed_seed_demo", [OUT / "dl_negative.log"]),
    ):
        result["run_id"] = log_mlflow(result, config, label, artifacts, skip=skip_mlflow)
    repeated_text += f"MLflow repeat run_id: {repeated['run_id']}\n"
    negative.append(f"MLflow changed-initialization run_id: {changed_init['run_id']}")
    write_outputs(
        (full, chunks),
        config,
        hashes,
        data_hash,
        repeated_text,
        negative,
        parity,
        memory_detail,
        memory_growth,
    )
    if not skip_mlflow:
        import mlflow

        for result in (full, chunks):
            with mlflow.start_run(run_id=result["run_id"]):
                for name in (
                    "training_curves.png",
                    "training_history.csv",
                    "dl_metrics.csv",
                    "memory_compare.csv",
                    "lab3_report.md",
                ):
                    mlflow.log_artifact(str(OUT / name))
    print(
        f"PASS full: Brier={full['metrics']['brier']['value']:.6f}; "
        f"{full['seconds']:.2f} s; MLflow={full['run_id']}"
    )
    print(
        f"PASS chunks: Brier={chunks['metrics']['brier']['value']:.6f}; "
        f"{chunks['seconds']:.2f} s; MLflow={chunks['run_id']}"
    )
    print(
        f"PASS: воспроизводимость {delta:.9g} <= {config.repro_tolerance}; "
        f"seed negative prediction delta {different:.6g}"
    )
    print(f"PASS: отчёт, модели и метрики: {OUT}")
    if any(row["status"] == "NOT_TESTED" for row in parity):
        print("CUDA отсутствует: CPU/CUDA не проверен. Выполните lab3.py parity на GPU.")


def verify(config):
    data_hash = verify_data(config)
    report = (OUT / "lab3_report.md").read_text(encoding="utf-8")
    for name in ("dl_model.pt", "dl_model_chunks.pt"):
        path = OUT / name
        digest = sha256(path)
        if digest not in report:
            raise AssertionError(f"Хеш {name} не совпадает с отчётом")
        model, mean, scale, temperature = load_checkpoint(path)
        if mean.shape != (30,) or scale.shape != (30,) or not np.isfinite(temperature):
            raise AssertionError(f"Ошибка структуры модели: {name}")
        if not torch.isfinite(model(torch.zeros(1, 30))).all():
            raise AssertionError("Некорректные веса модели")
        print(f"PASS {name}: SHA-256 {digest}")
    print(f"PASS исходный CSV: {data_hash}")
    parity_path = OUT / "device_parity.csv"
    if parity_path.is_file():
        with parity_path.open(encoding="utf-8", newline="") as handle:
            evidence = list(csv.DictReader(handle))
        if evidence and all(row["status"] == "PASS" for row in evidence):
            if {row["model"] for row in evidence} != {"dl_model.pt", "dl_model_chunks.pt"}:
                raise AssertionError("Неполный комплект доказательств CPU/CUDA")
            for row in evidence:
                if row["checkpoint_sha256"] != sha256(OUT / row["model"]):
                    raise AssertionError("CUDA-замер относится к другому чекпоинту")
                if not 0 <= float(row["max_diff"]) <= 1e-5 or int(row["n"]) <= 0:
                    raise AssertionError("Недействительная метрика паритета CPU/CUDA")
            print("PASS CUDA evidence: два чекпоинта, хеши совпадают, max_diff <= 1e-5")
        else:
            print("WARN: CPU/CUDA parity не проверен, нужен реальный GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "verify", "parity", "_profile", "_stream_profile")
    )
    parser.add_argument("argument", nargs="?", help="Режим для внутреннего замера RSS")
    parser.add_argument("--no-mlflow", action="store_true", help="Только локальная проверка")
    args = parser.parse_args()
    config = load_config()
    if args.command == "run":
        run(config, skip_mlflow=args.no_mlflow)
    elif args.command == "verify":
        verify(config)
    elif args.command == "parity":
        verify(config)
        rows = checkpoint_device_parity(config, strict_cuda=True)
        write_parity_evidence(rows)
        for row in rows:
            print(
                f"PASS {row['model']}: n={row['n']}; max difference={row['max_diff']:.9g}; "
                f"GPU={row['device']}; checkpoint_sha256={row['checkpoint_sha256']}"
            )
    elif args.command == "_profile":
        if args.argument not in ("full", "chunks"):
            parser.error("_profile требует full или chunks")
        warmup_torch()
        print(json.dumps(isolated_profile(args.argument, config)))
    elif args.command == "_stream_profile":
        if not args.argument:
            parser.error("_stream_profile требует путь к CSV")
        print(json.dumps(isolated_stream_profile(args.argument, config)))


if __name__ == "__main__":
    main()
