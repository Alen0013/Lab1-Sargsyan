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
    assert [row["rows"] for row in memory] == [569, 2276]
    assert max(row["max_chunk"] for row in memory) <= config.chunk_size
    assert growth <= 2.0


def test_cpu_gpu_parity_reports_unavailable_or_pass():
    if lab3.torch.cuda.is_available():
        pytest.skip("Полная проверка GPU выполняется при запуске lab3.py run")
    config = lab3.load_config().model_copy(update={"max_epochs": 3, "patience": 2})
    result = lab3.measure("full", config)
    parity = lab3.device_parity(result, config)
    assert parity["status"] == "NOT_TESTED"
    assert parity["max_diff"] is None
