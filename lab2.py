"""ЛР2, вариант 25. Два способа чтения и одна калиброванная логистическая модель."""

import argparse
import csv
import hashlib
import subprocess
import time
import tracemalloc
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB2"
EXPECTED_SHA256 = "fed3eb72d0575ef6192293f5093c6e801b1476b577d0386bf4455504522172ed"
CLASSES = np.array([0, 1])
METRICS = ("accuracy", "recall_malignant", "brier", "ece", "log_loss")


class Config(BaseModel):
    """Настройки эксперимента; неизвестные и недопустимые поля запрещены."""

    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    data_path: str = Field(min_length=1)
    chunk_size: int = Field(ge=2, le=4096)
    preprocessing: Literal["standard_scaler"] = "standard_scaler"
    estimator: Literal["sgd_logistic"] = "sgd_logistic"
    calibrator: Literal["sigmoid"] = "sigmoid"
    seed: int = Field(ge=0)
    epochs: int = Field(ge=1, le=30)
    alpha: float = Field(gt=0, le=1)
    learning_rate: float = Field(gt=0, le=1)
    test_fraction: float = Field(gt=0, lt=1)
    calibration_fraction: float = Field(gt=0, lt=1)
    calibration_limit: int = Field(ge=20, le=4096)
    bootstrap_samples: int = Field(ge=50, le=2000)
    bins: int = Field(ge=2, le=50)

    @model_validator(mode="after")
    def valid_fractions(self):
        if self.test_fraction + self.calibration_fraction >= 0.8:
            raise ValueError("Для обучения должно оставаться не менее 20% данных")
        if not self.author.strip():
            raise ValueError("Имя автора не заполнено")
        return self


def load_config(path=ROOT / "configs/lab2.yaml"):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config.model_validate(data)


def raw_path(config):
    path = (ROOT / config.data_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Не найден исходный файл: {path}")
    return path


def check_data(path):
    """Проверяем файл потоково, не помещая его целиком в оперативную память."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(64 * 1024), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"DATA_HASH_MISMATCH: {digest}")
    return digest


class Reader:
    """full хранит CSV в памяти; chunks читает только порции."""

    def __init__(self, mode, config):
        self.mode = mode
        self.config = config
        self.path = raw_path(config)
        if mode not in ("full", "chunks"):
            raise ValueError(f"Неизвестный режим: {mode}")
        self.full = pd.read_csv(self.path, skiprows=1, header=None) if mode == "full" else None

    def rows(self):
        size = self.config.chunk_size
        if self.full is None:
            frames = pd.read_csv(self.path, skiprows=1, header=None, chunksize=size)
        else:
            frames = (
                self.full.iloc[start : start + size] for start in range(0, len(self.full), size)
            )
        rng = np.random.default_rng(self.config.seed)
        train_cutoff = 1 - self.config.test_fraction - self.config.calibration_fraction
        calib_cutoff = 1 - self.config.test_fraction
        for frame in frames:
            x = frame.iloc[:, :-1].to_numpy(dtype=float)
            if x.shape[1] != 30 or not np.isfinite(x).all():
                raise ValueError("Ожидаются 30 числовых признаков без NaN/Inf")
            source_y = frame.iloc[:, -1].to_numpy(dtype=int)
            if not np.isin(source_y, [0, 1]).all():
                raise ValueError("Ожидаются классы 0 и 1")
            y = (source_y == 0).astype(int)  # 1 — malignant
            choice = rng.random(len(y))
            split = np.where(
                choice < train_cutoff, "train", np.where(choice < calib_cutoff, "cal", "test")
            )
            yield x, y, split


def train(mode, config):
    reader = Reader(mode, config)
    scaler = StandardScaler()
    train_count = train_positive = 0
    for x, y, split in reader.rows():
        mask = split == "train"
        if mask.any():
            scaler.partial_fit(x[mask])  # только train, без утечки из cal/test
            train_count += int(mask.sum())
            train_positive += int(y[mask].sum())
    if train_count == 0 or train_positive in (0, train_count):
        raise ValueError("Недостаточно данных для обучения")

    estimator = SGDClassifier(
        loss="log_loss",
        alpha=config.alpha,
        learning_rate="constant",
        eta0=config.learning_rate,
        shuffle=False,
        random_state=config.seed,
    )
    for _ in range(config.epochs):
        for x, y, split in reader.rows():
            mask = split == "train"
            if mask.any():
                estimator.partial_fit(scaler.transform(x[mask]), y[mask], classes=CLASSES)
    base_model = make_pipeline(scaler, estimator)

    # Ограниченный буфер для обучения сигмоидального калибратора.
    # Для текущего датасета (569 строк) в него попадает вся calibration-часть.
    random = np.random.default_rng(config.seed + 101)
    calibration_x, calibration_y = [], []
    seen = 0
    for x, y, split in reader.rows():
        for item, label in zip(x[split == "cal"], y[split == "cal"]):
            seen += 1
            if len(calibration_y) < config.calibration_limit:
                calibration_x.append(item.copy())
                calibration_y.append(int(label))
            else:
                replace = int(random.integers(seen))
                if replace < config.calibration_limit:
                    calibration_x[replace] = item.copy()
                    calibration_y[replace] = int(label)
    if len(set(calibration_y)) < 2:
        raise ValueError("Для калибровки нужны оба класса")
    calibrated = CalibratedClassifierCV(FrozenEstimator(base_model), method="sigmoid")
    calibrated.fit(np.asarray(calibration_x), np.asarray(calibration_y))
    counts = {"train": train_count, "calibration": seen, "test": 0}
    return reader, base_model, calibrated, train_positive / train_count, counts


class OnlineMetrics:
    """Метрики и пуассоновский бутстрэп с постоянным расходом памяти."""

    def __init__(self, config):
        self.n = 0
        self.bootstrap_n = np.zeros(config.bootstrap_samples)
        self.sum_values = {name: 0.0 for name in METRICS if name != "ece"}
        self.boot_values = {
            name: np.zeros(config.bootstrap_samples) for name in METRICS if name != "ece"
        }
        self.bin_count = np.zeros(config.bins)
        self.bin_difference = np.zeros(config.bins)
        self.boot_difference = np.zeros((config.bootstrap_samples, config.bins))
        self.boot_positive = np.zeros(config.bootstrap_samples)
        self.boot_true_positive = np.zeros(config.bootstrap_samples)
        self.positive = self.true_positive = 0
        self.bins = config.bins

    def add(self, y, p, weights):
        p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
        y = np.asarray(y, dtype=int)
        correct = ((p >= 0.5) == y).astype(float)
        positive = y == 1
        true_positive = correct * positive
        values = {
            "accuracy": correct,
            "brier": (p - y) ** 2,
            "log_loss": -(y * np.log(p) + (1 - y) * np.log1p(-p)),
        }
        self.n += len(y)
        self.positive += int(positive.sum())
        self.true_positive += int(true_positive.sum())
        self.bootstrap_n += weights.sum(axis=0)
        self.boot_positive += weights.T @ positive.astype(float)
        self.boot_true_positive += weights.T @ true_positive
        for name, value in values.items():
            self.sum_values[name] += float(value.sum())
            self.boot_values[name] += weights.T @ value
        index = np.minimum((p * self.bins).astype(int), self.bins - 1)
        one_hot = np.eye(self.bins)[index]
        difference = p - y
        self.bin_count += one_hot.sum(axis=0)
        self.bin_difference += one_hot.T @ difference
        self.boot_difference += weights.T @ (one_hot * difference[:, None])

    def summary(self):
        if self.n == 0 or self.positive == 0:
            raise ValueError("Нет тестовых строк нужных классов")
        direct = {name: value / self.n for name, value in self.sum_values.items()}
        direct["recall_malignant"] = self.true_positive / self.positive
        direct["ece"] = np.abs(self.bin_difference).sum() / self.n
        valid = self.bootstrap_n > 0
        boot = {
            name: value[valid] / self.bootstrap_n[valid] for name, value in self.boot_values.items()
        }
        boot["recall_malignant"] = self.boot_true_positive[valid] / np.maximum(
            self.boot_positive[valid], 1
        )
        boot["ece"] = np.abs(self.boot_difference[valid]).sum(axis=1) / self.bootstrap_n[valid]
        return {
            name: {
                "value": float(direct[name]),
                "low": float(np.quantile(boot[name], 0.025)),
                "high": float(np.quantile(boot[name], 0.975)),
            }
            for name in METRICS
        }


def evaluate(reader, base_model, calibrated, prevalence, config):
    scores = {name: OnlineMetrics(config) for name in ("baseline", "logreg", "calibrated")}
    rng = np.random.default_rng(config.seed + 202)
    count = 0
    for x, y, split in reader.rows():
        mask = split == "test"
        if not mask.any():
            continue
        x_test, y_test = x[mask], y[mask]
        count += len(y_test)
        weights = rng.poisson(1, (len(y_test), config.bootstrap_samples)).astype(float)
        predictions = {
            "baseline": np.full(len(y_test), prevalence),
            "logreg": base_model.predict_proba(x_test)[:, 1],
            "calibrated": calibrated.predict_proba(x_test)[:, 1],
        }
        for name, p in predictions.items():
            scores[name].add(y_test, p, weights)
    return {name: value.summary() for name, value in scores.items()}, count


def measure(mode, config):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        reader, base, calibrated, prevalence, counts = train(mode, config)
        metrics, counts["test"] = evaluate(reader, base, calibrated, prevalence, config)
        seconds = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "mode": mode,
        "metrics": metrics,
        "seconds": seconds,
        "peak_mb": peak / 1024**2,
        "counts": counts,
        "model": calibrated,
    }


def negative_tests(config):
    problems = (
        ("Размер чанка 0", {"chunk_size": 0}),
        ("Отрицательный seed", {"seed": -1}),
        ("Неверная модель", {"estimator": "decision_tree"}),
    )
    lines = []
    for title, changes in problems:
        try:
            Config.model_validate(config.model_dump() | changes)
        except Exception as exc:
            lines.append(f"PASS: {title} — {type(exc).__name__}: {str(exc).splitlines()[0]}")
        else:
            raise AssertionError(f"Конфигурация ошибочно принята: {title}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config_negative_test.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unversioned"


def log_mlflow(result, config, model_path):
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow не установлен. Выполните: pip install -r requirements.txt"
        ) from exc
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("lab2_variant25")
    with mlflow.start_run(run_name=f"lab2_{result['mode']}") as run:
        mlflow.log_params(
            {
                "variant": config.variant,
                "mode": result["mode"],
                "chunk_size": config.chunk_size,
                "seed": config.seed,
                "epochs": config.epochs,
                "alpha": config.alpha,
                "preprocessing": config.preprocessing,
                "estimator": config.estimator,
                "learning_rate": config.learning_rate,
                "calibration": config.calibrator,
                "commit": git_commit(),
            }
        )
        scalars = {
            f"{model}_{metric}": values["value"]
            for model, all_metrics in result["metrics"].items()
            for metric, values in all_metrics.items()
        }
        scalars.update({"seconds": result["seconds"], "python_peak_mb": result["peak_mb"]})
        mlflow.log_metrics(scalars)
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(ROOT / "configs/lab2.yaml"))
        return run.info.run_id


def write_report(results, config, hashes, data_hash, reproducible):
    rows = []
    for result in results:
        for model, metrics in result["metrics"].items():
            for metric, values in metrics.items():
                rows.append(
                    {
                        "mode": result["mode"],
                        "model": model,
                        "metric": metric,
                        **values,
                        "run_id": result["run_id"],
                    }
                )
    with (OUT / "ml_metrics.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination, fieldnames=["mode", "model", "metric", "value", "low", "high", "run_id"]
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Лабораторная работа 2. ML-пайплайн: полный датасет и чанки",
        f"Вариант: **25 — калибровка вероятностей**. Автор: {config.author}.",
        f"Дата: {datetime.now().strftime('%d.%m.%Y')}. Коммит кода: `{git_commit()}`.",
        f"Исходный файл: `{config.data_path}`; SHA-256: `{data_hash}`.",
        "",
        "## Схема и обучение",
        f"Настройки: `configs/lab2.yaml` (Pydantic). `seed={config.seed}`, `chunk_size={config.chunk_size}`, `epochs={config.epochs}`, "
        f"`alpha={config.alpha}`, `learning_rate={config.learning_rate}`.",
        "Данные: Breast Cancer Wisconsin Diagnostic, 30 числовых признаков. Положительный класс — malignant (1).",
        f"Разбиение фиксируется seed: train {1 - config.calibration_fraction - config.test_fraction:.0%}, "
        f"calibration {config.calibration_fraction:.0%}, test {config.test_fraction:.0%}. "
        "Строка попадает в одну часть на основании фиксированной случайной последовательности; оба режима используют одинаковое разбиение.",
        "Модель: `StandardScaler` + логистическая регрессия `SGDClassifier(loss='log_loss', partial_fit)` "
        "+ `CalibratedClassifierCV(method='sigmoid')` на отдельной calibration-части.",
        "StandardScaler и SGD обучаются **только на train**. Калибратор обучается только на calibration. "
        "Test используется один раз для итоговой оценки. Гиперпараметры фиксированы заранее; поиска по test нет.",
        f"Для режима chunks данные читаются `pandas.read_csv(chunksize={config.chunk_size})`. "
        f"Буфер калибровки ограничен {config.calibration_limit} строками; "
        "метрики и пуассоновский бутстрэп считаются потоком, без накопления всей тестовой выборки.",
        "Базовый ориентир (baseline): постоянная вероятность malignant, равная доле этого класса на train.",
        "",
        "## Сравнение режимов",
        "| Режим | Test n | Brier после калибровки [95% ДИ] | ECE после калибровки [95% ДИ] | Accuracy [95% ДИ] | Пик Python-памяти, МиБ | Время, с | MLflow run_id |",
        "|---|---:|---|---|---|---:|---:|---|",
    ]
    for result in results:
        m = result["metrics"]["calibrated"]
        fmt = lambda x: f"{x['value']:.5f} [{x['low']:.5f}; {x['high']:.5f}]"  # noqa: E731
        lines.append(
            f"| {result['mode']} | {result['counts']['test']} | {fmt(m['brier'])} | {fmt(m['ece'])} | "
            f"{fmt(m['accuracy'])} | {result['peak_mb']:.2f} | {result['seconds']:.3f} | `{result['run_id']}` |"
        )
    lines.extend(
        [
            "",
            "95% доверительные интервалы получены пуассоновским бутстрэпом "
            f"({config.bootstrap_samples} повторов, фиксированное зерно). Полные значения и интервалы для "
            "baseline, логистической модели и калиброванной модели, включая полноту malignant и log loss, лежат в `ml_metrics.csv`.",
            "Время измерено через `time.perf_counter`, пик Python-памяти — `tracemalloc` (это не полная память RSS процесса). "
            "MLflow выполняется после измерений, поэтому накладные расходы логирования не входят в таблицу.",
            "",
            "## Сравнение с наивным ориентиром",
            "| Режим | Brier baseline [95% ДИ] | Brier без калибровки [95% ДИ] | Brier после калибровки [95% ДИ] |",
            "|---|---|---|---|",
        ]
    )
    for result in results:
        fmt = lambda x: f"{x['value']:.5f} [{x['low']:.5f}; {x['high']:.5f}]"  # noqa: E731
        m = result["metrics"]
        lines.append(
            f"| {result['mode']} | {fmt(m['baseline']['brier'])} | {fmt(m['logreg']['brier'])} | {fmt(m['calibrated']['brier'])} |"
        )
    delta = abs(
        results[0]["metrics"]["calibrated"]["brier"]["value"]
        - results[1]["metrics"]["calibrated"]["brier"]["value"]
    )
    lines.extend(
        [
            "",
            f"Абсолютное расхождение Brier между full и chunks: **{delta:.12g}** (по двум MLflow-прогонам выше).",
            f"Воспроизводимость повторного запуска режима chunks: **{'PASS' if reproducible else 'FAIL'}**, "
            "ключевые метрики совпали с допуском 1e-10 (`reproducibility.log`).",
            "",
            "## Модель, контрольные проверки и выводы",
            f"Основная модель: `ml_model.joblib`, SHA-256 `{hashes['full']}`. "
            "Модель chunks: `ml_model_chunks.joblib`, SHA-256 " + f"`{hashes['chunks']}`.",
            "Обе модели перезагружаются через `joblib.load`; воспроизведение предсказаний проверено скриптом `lab2.py`.",
            "`config_negative_test.log`: ошибки размера чанка, отрицательного зерна и неверного состава модели отклонены Pydantic.",
            "Тест `test_no_data_leakage` проверяет, что scaler не использует calibration/test. "
            "Проверка потокового режима подтверждает обработку порций не больше chunk_size.",
            "",
            f"1. Выполнено {len(results)} режима обучения (`lab2.py run`, MLflow run_id в таблице).",
            f"2. Разница Brier между режимами равна {delta:.12g} (`ml_metrics.csv`).",
            "3. Число отклонённых невалидных конфигураций — 3 (`config_negative_test.log`).",
            f"4. Повторный запуск с тем же зерном: {'совпадение' if reproducible else 'расхождение'} (`reproducibility.log`).",
            "",
            "Запуск: `python lab2.py run`; проверки: `python -m pytest -q`. "
            "Временные MLflow-файлы находятся в `mlruns/` и не включаются в Git.",
        ]
    )
    (OUT / "lab2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config):
    OUT.mkdir(parents=True, exist_ok=True)
    data_hash = check_data(raw_path(config))
    negative_tests(config)
    results = [measure(mode, config) for mode in ("full", "chunks")]
    repeat = measure("chunks", config)
    a, b = results[1]["metrics"], repeat["metrics"]
    reproducible = all(
        abs(a[name][metric]["value"] - b[name][metric]["value"]) <= 1e-10
        for name in a
        for metric in a[name]
    )
    (OUT / "reproducibility.log").write_text(
        f"Repeat chunks, seed={config.seed}: {'PASS' if reproducible else 'FAIL'}; "
        f"Brier={b['calibrated']['brier']['value']:.12f}\n",
        encoding="utf-8",
    )
    if not reproducible:
        raise RuntimeError("Повторный прогон не воспроизвёл метрики")
    files = {"full": OUT / "ml_model.joblib", "chunks": OUT / "ml_model_chunks.joblib"}
    hashes = {}
    for result in results:
        path = files[result["mode"]]
        joblib.dump(result["model"], path)
        loaded = joblib.load(path)
        sample = next(
            x for x, _, split in Reader(result["mode"], config).rows() if (split == "test").any()
        )
        if not np.allclose(loaded.predict_proba(sample), result["model"].predict_proba(sample)):
            raise RuntimeError("Загруженная модель дала другие предсказания")
        hashes[result["mode"]] = sha256(path)
        result["run_id"] = log_mlflow(result, config, path)
    write_report(results, config, hashes, data_hash, reproducible)
    for result in results:
        m = result["metrics"]["calibrated"]
        print(
            f"PASS {result['mode']}: Brier={m['brier']['value']:.6f}; "
            f"ECE={m['ece']['value']:.6f}; {result['seconds']:.3f} s; "
            f"{result['peak_mb']:.2f} MiB; MLflow={result['run_id']}"
        )
    print(f"PASS: отчёт и файлы: {OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "negative"))
    args = parser.parse_args()
    config = load_config()
    if args.command == "run":
        run(config)
    else:
        for line in negative_tests(config):
            print(line)


if __name__ == "__main__":
    main()
