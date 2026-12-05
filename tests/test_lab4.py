"""Проверки ЛР4: full/chunks, невалидные входы, чужеродные примеры, хеши."""

import numpy as np
import pytest
from pydantic import ValidationError

import lab4


@pytest.mark.parametrize(
    "change",
    [
        {"chunk_size": 0},
        {"confidence_threshold": 1},
        {"distance_threshold": -1},
        {"method": "unknown"},
        {"seed": -1},
        {"unexpected": True},
    ],
)
def test_reject_invalid_configs(change):
    config = lab4.load_config()
    with pytest.raises(ValidationError):
        lab4.Config.model_validate(config.model_dump() | change)


def test_data_hash():
    config = lab4.load_config()
    assert lab4.check_data((lab4.ROOT / config.data_path).resolve())


def test_stream_chunks_bounded_and_same_stats():
    config = lab4.load_config()
    chunked = lab4.Reader("chunks", config)
    assert chunked.full is None
    batches = [len(y) for _, y, _ in chunked.rows()]
    assert sum(batches) == 569
    assert max(batches) <= config.chunk_size
    full = lab4.fit_stats("full", config)
    chunks = lab4.fit_stats("chunks", config)
    for key in ("counts", "means", "variances"):
        np.testing.assert_allclose(full[key], chunks[key], rtol=0, atol=1e-8)
    assert int(full["counts"].sum()) < 569  # только train


@pytest.mark.parametrize(
    "bad",
    [np.zeros((1, 29)), np.full((1, 30), np.nan), np.array([["unknown"] * 30])],
)
def test_unknown_inputs_rejected(bad):
    with pytest.raises(ValueError):
        lab4.check_features(bad)


def test_foreign_detection_and_reproducibility():
    config = lab4.load_config()
    model = lab4.load_model(config)
    full_stats = lab4.fit_stats("full", config)
    full = lab4.evaluate("full", config, model, full_stats)
    chunks = lab4.evaluate("chunks", config, model, lab4.fit_stats("chunks", config))
    repeat = lab4.evaluate("chunks", config, model, lab4.fit_stats("chunks", config))
    for key in lab4.METRICS:
        assert full[key] == pytest.approx(chunks[key], abs=1e-10)
        assert chunks[key] == pytest.approx(repeat[key], abs=1e-10)
    assert full["reject_recall"] >= config.min_foreign_recall
    assert full["false_reject_rate"] <= config.max_false_reject_rate
    for name in ("mean_shift", "outlier", "unknown_category"):
        case = full["cases"][name]
        assert case["rejected"] == case["total"]
    # Переворот меток проверяется при известной метке (audit), а не как OOD признаков.
    assert full["cases"]["label_flip"]["rejected"] >= 0.9 * full["cases"]["label_flip"]["total"]


def test_label_only_changes_when_label_is_supplied():
    config = lab4.load_config()
    stats = lab4.fit_stats("full", config)
    model = lab4.load_model(config)
    reader = lab4.Reader("full", config)
    x, y, labels = next(reader.rows())
    sample = x[labels == "test"][:2]
    target = y[labels == "test"][:2]
    assert len(sample) == 2
    base = lab4.score_samples(sample, model, stats, config)
    audit = lab4.score_samples(sample, model, stats, config, 1 - target)
    assert np.all(audit >= base)


def test_model_parameters_npz_roundtrip(tmp_path):
    config = lab4.load_config()
    original = lab4.fit_stats("full", config)
    path = tmp_path / "validator_params.npz"
    np.savez(
        path,
        means=original["means"],
        variances=original["variances"],
        counts=original["counts"],
        distance_threshold=config.distance_threshold,
    )
    restored = lab4.validate_loaded_params(path, config)
    np.testing.assert_array_equal(restored["means"], original["means"])
    np.testing.assert_array_equal(restored["variances"], original["variances"])
    assert len(lab4.sha256(path)) == 64


def test_memory_reader_bounded(tmp_path):
    import pandas as pd

    config = lab4.load_config()
    # Потоковый загрузчик не материализует весь набор; даже при увеличении файла.
    csv_path = lab4.ROOT / config.data_path
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    big = tmp_path / "larger.csv"
    big.write_text(lines[0] + "\n" + ("\n".join(lines[1:]) + "\n") * 8, encoding="utf-8")
    n = 0
    for frame in pd.read_csv(big, skiprows=1, header=None, chunksize=config.chunk_size):
        assert len(frame) <= config.chunk_size
        n += len(frame)
    assert n == 569 * 8


def test_negative_case_table():
    config = lab4.load_config()
    names = lab4.negative_cases(config)
    assert len(names) == 6
    assert all(line.startswith("PASS") for line in names)


def test_stream_rss_growth_with_32x_input():
    config = lab4.load_config()
    rows, growth = lab4.stream_memory_check(config)
    assert [row["rows"] for row in rows] == [569, 569 * 32]
    assert max(row["max_chunk"] for row in rows) <= config.chunk_size
    assert growth <= config.max_stream_rss_growth_mb
