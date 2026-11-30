"""Простые проверки ЛР3, вариант 25."""

import numpy as np
import pytest
from pydantic import ValidationError

import lab3


@pytest.mark.parametrize(
    "change",
    [{"batch_size": 0}, {"seed": -1}, {"hidden1": 0}, {"unexpected": True}],
)
def test_invalid_config(change):
    original = lab3.load_config().model_dump()
    with pytest.raises(ValidationError):
        lab3.Config.model_validate(original | change)


def test_data_hash():
    assert lab3.verify_data(lab3.load_config()) == lab3.EXPECTED_DATA_SHA256


def test_streamed_batches_and_matching_partitions():
    config = lab3.load_config()
    full = lab3.Reader("full", config)
    chunks = lab3.Reader("chunks", config)
    assert chunks.full is None
    scaler, counts = lab3.fit_scaler(full)
    scaler_chunks, counts_chunks = lab3.fit_scaler(chunks)
    assert counts == counts_chunks
    assert sum(counts.values()) == 569
    np.testing.assert_allclose(scaler.mean_, scaler_chunks.mean_, rtol=0, atol=1e-10)
    for subset in counts:
        full_loader = full.loader(subset, scaler.mean_, scaler.scale_)
        chunk_loader = chunks.loader(subset, scaler.mean_, scaler.scale_)
        first = list(full_loader)
        second = list(chunk_loader)
        assert len(first) == len(second)
        for (x1, y1), (x2, y2) in zip(first, second):
            np.testing.assert_allclose(x1.numpy(), x2.numpy(), rtol=0, atol=1e-6)
            np.testing.assert_equal(y1.numpy(), y2.numpy())


def test_scaler_no_leakage():
    reader = lab3.Reader("chunks", lab3.load_config())
    scaler, _ = lab3.fit_scaler(reader)
    train, everything = [], []
    for x, _, split in reader.frames():
        train.append(x[split == "train"])
        everything.append(x)
    np.testing.assert_allclose(scaler.mean_, np.vstack(train).mean(axis=0), atol=1e-10)
    assert np.max(np.abs(scaler.mean_ - np.vstack(everything).mean(axis=0))) > 1e-5


def test_train_modes_repeat_and_checkpoint(tmp_path):
    config = lab3.load_config().model_copy(update={"max_epochs": 6, "patience": 3})
    lab3.warmup_torch()
    full = lab3.measure("full", config)
    stream = lab3.measure("chunks", config)
    repeat = lab3.measure("chunks", config)
    for metric in lab3.METRICS:
        a, b, c = (result["metrics"][metric]["value"] for result in (full, stream, repeat))
        assert a == pytest.approx(b, abs=1e-7)
        assert b == pytest.approx(c, abs=1e-7)
    path = tmp_path / "model.pt"
    assert lab3.save_checkpoint(full, path, config) == lab3.sha256(path)
    model, mean, scale, temperature = lab3.load_checkpoint(path)
    assert len(mean) == len(scale) == 30
    assert model.layers[0].in_features == 30
    assert temperature > 0


def test_unfixed_seed_changes_predictions():
    config = lab3.load_config().model_copy(update={"max_epochs": 4, "patience": 2})
    lab3.warmup_torch()
    first = lab3.measure("full", config)
    second = lab3.measure("full", config, init_seed=config.seed + 1)
    assert max(abs(a - b) for a, b in zip(first["first_probs"], second["first_probs"])) > 1e-6


def test_stream_memory_is_bounded():
    config = lab3.load_config()
    memory, growth = lab3.stream_memory_check(config)
    assert [row["rows"] for row in memory] == [569, 569 * 32]
    assert max(row["max_chunk"] for row in memory) <= config.chunk_size
    assert growth <= 8.0
    assert all(row["rss_peak_mb"] >= row["rss_start_mb"] for row in memory)


def test_cpu_gpu_parity_reports_unavailable_or_pass():
    if lab3.torch.cuda.is_available():
        pytest.skip("Полная проверка GPU выполняется при запуске lab3.py run")
    config = lab3.load_config().model_copy(update={"max_epochs": 3, "patience": 2})
    result = lab3.measure("full", config)
    parity = lab3.device_parity(result, config)
    assert parity["status"] == "NOT_TESTED"
    assert parity["max_diff"] is None


def test_rss_measurement_two_isolated_processes():
    config = lab3.load_config().model_copy(update={"max_epochs": 5, "patience": 2})
    # Проверяем механизм профилирования RSS на выделенных процессах.
    row = lab3.run_isolated_worker("_stream_profile", lab3.data_path(config))
    assert row["rows"] == 569
    assert row["max_chunk"] <= config.chunk_size
    assert row["rss_peak_mb"] >= row["rss_start_mb"] > 0
    assert row["sampling_ms"] == 5


def test_cuda_parity_requires_real_gpu():
    if lab3.torch.cuda.is_available():
        pytest.skip("CUDA есть: факт паритета проверяется отдельной командой parity")
    with pytest.raises(RuntimeError, match="CUDA не найдена"):
        lab3.checkpoint_device_parity(lab3.load_config(), strict_cuda=True)


def test_mlflow_does_not_require_rss_for_repeat_runs(monkeypatch):
    """Повтор/изменённый seed не имеют RSS-полей, это штатная ситуация."""
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    logged = []
    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        set_experiment=lambda name: None,
        start_run=lambda run_name: nullcontext(
            SimpleNamespace(info=SimpleNamespace(run_id="test"))
        ),
        log_params=lambda params: None,
        log_metrics=lambda metrics: logged.append(metrics),
        log_artifact=lambda artifact: None,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    config = lab3.load_config()
    base = {
        "mode": "chunks",
        "init_seed": config.seed,
        "metrics": {"brier": {"value": 0.04}},
        "seconds": 0.4,
        "temperature": 1.2,
        "curves": [{"val_loss": 0.1}],
    }
    assert lab3.log_mlflow(base, config, "lab3_chunks_repeat", []) == "test"
    assert "rss_peak_mb" not in logged[-1]
    assert "rss_delta_mb" not in logged[-1]

    measured = {**base, "rss_peak_mb": 180.0, "rss_delta_mb": 12.5}
    assert lab3.log_mlflow(measured, config, "lab3_chunks", []) == "test"
    assert logged[-1]["rss_peak_mb"] == 180.0
    assert logged[-1]["rss_delta_mb"] == 12.5

    # Неполные измерения не должны скрываться.
    with pytest.raises(ValueError, match="Неполный RSS"):
        lab3.log_mlflow({**base, "rss_peak_mb": 180.0}, config, "bad", [])
