"""ЛР5, вариант 25: простой генератор табличных синтетических данных."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB5"
DATA_SHA256 = "fed3eb72d0575ef6192293f5093c6e801b1476b577d0386bf4455504522172ed"
FEATURES = [f"feature_{i:02d}" for i in range(1, 31)]
TARGET = "malignant"


class Drift(BaseModel):
    """Регулируемые изменения синтетических данных."""

    model_config = ConfigDict(extra="forbid")
    mean_shift_std: float = Field(default=0, ge=0, le=3)
    malignant_share: float | None = Field(default=None, ge=0, le=1)
    label_flip_fraction: float = Field(default=0, ge=0, le=0.5)
    seasonal_amplitude: float = Field(default=0, ge=0, le=3)
    seasonal_period: int = Field(default=24, ge=2, le=10000)


class Config(BaseModel):
    """Схема настроек. Ошибочные и неизвестные значения запрещены."""

    model_config = ConfigDict(extra="forbid")
    author: str = Field(min_length=1)
    variant: Literal[25] = 25
    data_path: str = Field(min_length=1)
    mode: Literal["similar", "random", "both"] = "both"
    n_rows: int = Field(ge=100, le=100000)
    seed: int = Field(ge=0)
    psi_bins: int = Field(ge=3, le=20)
    similar_noise_std: float = Field(ge=0, le=0.2)
    drift: Drift = Field(default_factory=Drift)


def load_config(path=ROOT / "configs/lab5.yaml"):
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unversioned"


def real_data(config):
    """Читаем закреплённый CSV, превращаем malignant в положительный класс 1."""
    path = (ROOT / config.data_path).resolve()
    if not path.is_file() or file_hash(path) != DATA_SHA256:
        raise ValueError("DATA_HASH_MISMATCH: исходный CSV отсутствует или изменён")
    raw = pd.read_csv(path, skiprows=1, header=None)
    if raw.shape[1] != 31 or not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError("Нужны 30 числовых признаков и бинарная метка")
    source_labels = raw.iloc[:, -1].to_numpy(dtype=int)
    if not np.isin(source_labels, [0, 1]).all():
        raise ValueError("Классы должны быть 0 или 1")
    values = raw.iloc[:, :-1].to_numpy(dtype=np.float64)
    data = pd.DataFrame(values, columns=FEATURES)
    data[TARGET] = (source_labels == 0).astype(int)
    return data


def generate(mode, config, reference):
    """Похожие: бутстрэп и небольшой шум. Случайные: независимый гауссов шум."""
    if mode not in ("similar", "random"):
        raise ValueError(f"Неизвестный режим: {mode}")
    rng = np.random.default_rng(config.seed + (0 if mode == "similar" else 1000))
    real_x = reference[FEATURES].to_numpy(dtype=np.float64)
    real_y = reference[TARGET].to_numpy(dtype=int)
    minimum, maximum = real_x.min(axis=0), real_x.max(axis=0)
    deviation = np.maximum(real_x.std(axis=0), 1e-12)
    portion = float(
        real_y.mean() if config.drift.malignant_share is None else config.drift.malignant_share
    )
    n = config.n_rows
    labels = np.zeros(n, dtype=int)
    labels[: round(n * portion)] = 1
    rng.shuffle(labels)

    if mode == "similar":
        samples = np.empty((n, len(FEATURES)), dtype=np.float64)
        for label in (0, 1):
            which = np.flatnonzero(labels == label)
            if len(which):
                pool = real_x[real_y == label]
                samples[which] = pool[rng.integers(len(pool), size=len(which))]
        if config.similar_noise_std:
            samples += rng.normal(size=samples.shape) * deviation * config.similar_noise_std
    else:
        samples = rng.normal(
            loc=real_x.mean(axis=0), scale=1.5 * deviation, size=(n, len(FEATURES))
        )

    # Дрейф. Для табличного профиля сезонность — искусственный периодический сдвиг
    # feature_01 по номеру строки, а не утверждение о наличии времени в исходном CSV.
    samples += config.drift.mean_shift_std * deviation
    if config.drift.seasonal_amplitude:
        phase = np.arange(n) * (2 * np.pi / config.drift.seasonal_period)
        samples[:, 0] += config.drift.seasonal_amplitude * deviation[0] * np.sin(phase)
    np.clip(samples, minimum, maximum, out=samples)
    if config.drift.label_flip_fraction:
        chosen = rng.choice(n, size=round(n * config.drift.label_flip_fraction), replace=False)
        labels[chosen] = 1 - labels[chosen]

    result = pd.DataFrame(samples, columns=FEATURES)
    result[TARGET] = labels
    return result


def to_bytes(frame):
    """Одинаковые seed и конфигурация дают строго одинаковые байты CSV."""
    return frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode("utf-8")


def psi_ks(reference, synthetic, bins):
    """PSI по квантилям реальных данных и KS по эмпирическим функциям распределения."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(synthetic, dtype=float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("PSI/KS требуют непустые выборки")
    cuts = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[-np.inf, cuts, np.inf]
    p = np.maximum(np.histogram(a, bins=edges)[0] / len(a), 1e-6)
    q = np.maximum(np.histogram(b, bins=edges)[0] / len(b), 1e-6)
    psi = float(np.sum((q - p) * np.log(q / p)))
    grid = np.unique(np.r_[a, b])
    a_sorted, b_sorted = np.sort(a), np.sort(b)
    ks = float(
        np.max(
            np.abs(
                np.searchsorted(a_sorted, grid, side="right") / len(a)
                - np.searchsorted(b_sorted, grid, side="right") / len(b)
            )
        )
    )
    return psi, ks


def compare(mode, reference, synthetic, config):
    rows = []
    for feature in FEATURES + [TARGET]:
        p, k = psi_ks(reference[feature], synthetic[feature], config.psi_bins)
        rows.append(
            {
                "mode": mode,
                "feature": feature,
                "real_mean": float(reference[feature].mean()),
                "synthetic_mean": float(synthetic[feature].mean()),
                "psi": p,
                "ks": k,
            }
        )
    return rows


def log_mlflow(mode, config, scores, dataset_path):
    """Локальные эксперименты не публикуются, в отчёт пишутся реальные run_id."""
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("lab5_variant25")
    with mlflow.start_run(run_name=f"lab5_{mode}") as run:
        mlflow.log_params(
            {
                "variant": 25,
                "mode": mode,
                "n_rows": config.n_rows,
                "seed": config.seed,
                "mean_shift_std": config.drift.mean_shift_std,
                "malignant_share": str(config.drift.malignant_share),
                "label_flip_fraction": config.drift.label_flip_fraction,
                "seasonal_amplitude": config.drift.seasonal_amplitude,
                "commit": git_commit(),
            }
        )
        mlflow.log_metrics(
            {
                "mean_psi": float(
                    np.mean([row["psi"] for row in scores if row["feature"] != TARGET])
                ),
                "mean_ks": float(
                    np.mean([row["ks"] for row in scores if row["feature"] != TARGET])
                ),
            }
        )
        mlflow.log_artifact(str(dataset_path))
        mlflow.log_artifact(str(ROOT / "configs/lab5.yaml"))
        return run.info.run_id


def run_tests(output):
    """Сохраняем настоящее выполнение pytest-cov, требуемое заданием."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_lab5.py",
        "-q",
        "--cov=lab5",
        "--cov-report=term-missing",
        "--cov-fail-under=80",
    ]
    with tempfile.TemporaryDirectory() as coverage_dir:
        env = os.environ.copy()
        env["COVERAGE_FILE"] = str(Path(coverage_dir) / ".coverage")
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False, env=env
        )
    log = completed.stdout + completed.stderr
    (output / "generator_tests.log").write_text(log, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError("Тесты ЛР5 или покрытие 80% не пройдены, см. generator_tests.log")
    result = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+)%", log, flags=re.MULTILINE)
    return int(result.group(1)) if result else None


def run(config, output=None, register_mlflow=True, check_tests=True):
    out = Path(output) if output is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    reference = real_data(config)
    modes = ("similar", "random") if config.mode == "both" else (config.mode,)
    comparison, details = [], []
    for mode in modes:
        synthetic = generate(mode, config, reference)
        payload = to_bytes(synthetic)
        repeated = to_bytes(generate(mode, config, reference))
        if payload != repeated:
            raise AssertionError(f"Режим {mode}: повторное создание не совпало побайтово")
        destination = out / f"synthetic_{mode}.csv"
        destination.write_bytes(payload)
        score = compare(mode, reference, synthetic, config)
        comparison.extend(score)
        run_id = (
            log_mlflow(mode, config, score, destination) if register_mlflow else "NOT_LOGGED_TEST"
        )
        values = [r for r in score if r["feature"] != TARGET]
        details.append(
            {
                "mode": mode,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "run_id": run_id,
                "mean_psi": float(np.mean([r["psi"] for r in values])),
                "mean_ks": float(np.mean([r["ks"] for r in values])),
                "similar_pass": sum(r["ks"] <= 0.1 or r["psi"] <= 0.1 for r in values),
                "random_pass": sum(r["psi"] >= 0.2 for r in values),
                "class_share": float(synthetic[TARGET].mean()),
            }
        )
    pd.DataFrame(comparison).to_csv(
        out / "synthetic_metrics.csv", index=False, float_format="%.12g"
    )
    manifest = {
        "variant": 25,
        "author": config.author,
        "data_sha256": DATA_SHA256,
        "git_commit": git_commit(),
        "configuration": config.model_dump(),
        "outputs": details,
    }
    (out / "generator_config.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    coverage = run_tests(out) if check_tests else None
    write_report(out, manifest, config, reference, coverage)
    for row in details:
        print(
            f"PASS {row['mode']}: PSI mean={row['mean_psi']:.4f}, "
            f"KS mean={row['mean_ks']:.4f}, SHA256={row['sha256'][:12]}, "
            f"MLflow={row['run_id']}"
        )
    if coverage is not None:
        print(f"PASS pytest-cov: {coverage}% (минимум 80%)")
    print(f"PASS: файлы ЛР5 созданы в {out}")
    return manifest


def write_report(output, manifest, config, real, coverage):
    lines = [
        "# Лабораторная работа 5 — управляемый генератор синтетических данных",
        "",
        f"Вариант: **25 — калибровка уверенности**. Автор: {config.author}.",
        f"Дата: {datetime.now().strftime('%d.%m.%Y')}. Коммит кода: `{manifest['git_commit']}`.",
        f"Данные: `{config.data_path}`, SHA-256 `{DATA_SHA256}`.",
        "",
        "## Настройки и генерация",
        "",
        f"Схема Pydantic: `configs/lab5.yaml`; режим `{config.mode}`, "
        f"объём {config.n_rows}, seed={config.seed}, число корзин PSI={config.psi_bins}.",
        "Вариант P1 (табличный). `similar`: бутстрэп в каждом классе с небольшим шумом; "
        "`random`: независимый гауссов шум (1.5σ), обрезанный по наблюдаемым диапазонам.",
        "Ручки дрейфа: сдвиг средних (в стандартных отклонениях), доля класса malignant, "
        "переворот доли меток и сезонная амплитуда. Последняя добавляет искусственный "
        "периодический сдвиг первого признака по номеру строки; исходные данные не являются временным рядом.",
        "После изменения признаков значения ограничиваются наблюдаемыми минимумами/максимумами.",
        f"Доля malignant в реальном CSV: {real[TARGET].mean():.5f} (`lab5.py real_data`).",
        "",
        "## Сравнение режимов (30 числовых признаков)",
        "",
        "| Режим | Средний PSI | Средний KS | PSI ≤ 0.1 или KS ≤ 0.1 | PSI ≥ 0.2 | "
        "Доля malignant | MLflow run_id | Вердикт |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in manifest["outputs"]:
        if row["mode"] == "similar":
            ok = row["similar_pass"] >= 24
            condition = f"{row['similar_pass']}/30 (нужно ≥ 24)"
        else:
            ok = row["random_pass"] >= 15
            condition = f"{row['random_pass']}/30 (нужно ≥ 15)"
        lines.append(
            f"| {row['mode']} | {row['mean_psi']:.4f} | {row['mean_ks']:.4f} | "
            f"{row['similar_pass']}/30 | {row['random_pass']}/30 | {row['class_share']:.4f} | "
            f"`{row['run_id']}` | {'PASS' if ok else 'НЕ ДОСТИГНУТО'}: {condition} |"
        )
    lines.extend(
        [
            "",
            "Источник чисел: `synthetic_metrics.csv` и `generator_config.json`; "
            "пороги — из задания. PSI/KS для метки класса приведены отдельной строкой CSV.",
            "",
            "## Воспроизводимость и негативные проверки",
            "",
            "Повторная генерация с тем же seed даёт полностью одинаковые байты CSV (проверяется "
            "в `lab5.py run` и `lab5.py verify`). Хеши синтетических CSV:",
        ]
    )
    for row in manifest["outputs"]:
        lines.append(f"- `{row['mode']}`: SHA-256 `{row['sha256']}`.")
    lines.extend(
        [
            "Негативные проверки `tests/test_lab5.py`: плохие конфигурации отклоняются "
            "Pydantic, изменение seed нарушает совпадение хеша, каждая ручка дрейфа "
            "проверена на изменение соответствующих данных.",
            "",
            "## Покрытие тестами",
            "",
            "| Проверка | Результат | Источник |",
            "|---|---|---|",
            f"| pytest-cov для `lab5.py` | "
            f"{str(coverage) + '%' if coverage is not None else 'при локальной сборке не измерено'} "
            "(минимум 80%) | `generator_tests.log` |",
            "",
            "## Выводы",
            "",
            "1. Построены два режима генерации (`synthetic_similar.csv` и `synthetic_random.csv`).",
            "2. Для каждого режима рассчитаны PSI, KS, средние по признакам и доля класса "
            "(`synthetic_metrics.csv`).",
            "3. Повтор каждого режима дал одинаковые байты и SHA-256 (`generator_config.json`).",
            "4. Управляемый дрейф и невалидные конфигурации проверяются тестами "
            "(`generator_tests.log`).",
            "",
            "Команды: `python lab5.py run`, `python lab5.py verify`, `python -m pytest -q`.",
            "MLflow хранится локально в `mlruns/` и не включается в Git.",
        ]
    )
    (output / "lab5_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(config, output=None):
    out = Path(output) if output is not None else OUT
    reference = real_data(config)
    manifest = json.loads((out / "generator_config.json").read_text(encoding="utf-8"))
    if manifest["configuration"] != config.model_dump():
        raise AssertionError("Настройки не совпадают с манифестом")
    for item in manifest["outputs"]:
        mode = item["mode"]
        path = out / f"synthetic_{mode}.csv"
        expected = hashlib.sha256(to_bytes(generate(mode, config, reference))).hexdigest()
        if file_hash(path) != item["sha256"] or expected != item["sha256"]:
            raise AssertionError(f"REPRODUCIBILITY_FAIL: {mode}")
        print(f"PASS {mode}: одинаковые байты, SHA-256 {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    args = parser.parse_args()
    config = load_config()
    if args.command == "run":
        run(config)
    else:
        verify(config)


if __name__ == "__main__":
    main()
