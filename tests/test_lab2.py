import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.preprocessing import StandardScaler

import lab2


@pytest.mark.parametrize("broken", [{"chunk_size": 0}, {"seed": -1}, {"extra_parameter": 1}])
def test_invalid_config(broken):
    with pytest.raises(ValidationError):
        lab2.Config.model_validate(lab2.load_config().model_dump() | broken)


def test_source_hash():
    config = lab2.load_config()
    assert lab2.check_data(lab2.raw_path(config)) == lab2.EXPECTED_SHA256


def test_stream_only_reads_fixed_chunks():
    config = lab2.load_config()
    reader = lab2.Reader("chunks", config)
    assert reader.full is None
    sizes = [len(y) for _, y, _ in reader.rows()]
    assert sum(sizes) == 569
    assert max(sizes) <= config.chunk_size


def test_no_data_leakage():
    config = lab2.load_config()
    reader, base, _, _, counts = lab2.train("full", config)
    train_x = np.vstack(
        [x[parts == "train"] for x, _, parts in reader.rows() if (parts == "train").any()]
    )
    all_x = np.vstack([x for x, _, _ in reader.rows()])
    scaler = base.named_steps["standardscaler"]
    assert len(train_x) == counts["train"]
    np.testing.assert_allclose(scaler.mean_, train_x.mean(axis=0), rtol=0, atol=1e-12)
    # Ловушка: намеренное масштабирование по ВСЕМ данным не должно пройти проверку.
    wrong_scaler = StandardScaler().fit(all_x)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(scaler.mean_, wrong_scaler.mean_, rtol=0, atol=1e-10)


def test_modes_match_and_reproduce():
    config = lab2.load_config()
    full = lab2.measure("full", config)
    chunks = lab2.measure("chunks", config)
    again = lab2.measure("chunks", config)
    assert full["counts"] == chunks["counts"] == again["counts"]
    for name in ("baseline", "logreg", "calibrated"):
        for metric in lab2.METRICS:
            first = full["metrics"][name][metric]["value"]
            second = chunks["metrics"][name][metric]["value"]
            repeated = again["metrics"][name][metric]["value"]
            assert first == pytest.approx(second, abs=1e-10)
            assert second == pytest.approx(repeated, abs=1e-10)


def test_online_ece():
    config = lab2.load_config()
    score = lab2.OnlineMetrics(config)
    samples = np.array([0, 1, 0, 1])
    probability = np.array([0.0, 0.2, 0.8, 1.0])
    weights = np.ones((4, config.bootstrap_samples))
    score.add(samples, probability, weights)
    assert score.summary()["ece"]["value"] == pytest.approx(0.4)


def test_chunk_memory_stays_bounded_as_file_grows(tmp_path):
    import tracemalloc

    config = lab2.load_config()
    original = lab2.raw_path(config).read_text(encoding="utf-8")
    first_line, _, data = original.partition("\n")
    peaks = []
    for copies in (1, 4):
        source = tmp_path / f"data_{copies}.csv"
        source.write_text(first_line + "\n" + data * copies, encoding="utf-8")
        local = config.model_copy(update={"data_path": str(source)})
        tracemalloc.start()
        try:
            count = 0
            for x, _, _ in lab2.Reader("chunks", local).rows():
                assert len(x) <= config.chunk_size
                count += len(x)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert count == 569 * copies
        peaks.append(peak)
    # Увеличение файла в 4 раза не должно вести к росту памяти вместе с числом строк.
    assert peaks[1] <= peaks[0] + 2 * 1024 * 1024
