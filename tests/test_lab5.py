"""ЛР5: схема, границы данных, PSI/KS, дрейф и строгая воспроизводимость."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

import lab5


@pytest.fixture(scope="module")
def source():
    config = lab5.load_config()
    return config, lab5.real_data(config)


@pytest.mark.parametrize(
    "patch",
    [
        {"mode": "unknown"},
        {"n_rows": -1},
        {"seed": -1},
        {"psi_bins": 1},
        {"additional": "forbidden"},
        {"drift": {"malignant_share": 1.5}},
        {"drift": {"label_flip_fraction": -0.1}},
        {"drift": {"seasonal_period": 0}},
    ],
)
def test_bad_config(patch, source):
    config, _ = source
    with pytest.raises(ValidationError):
        lab5.Config.model_validate(config.model_dump() | patch)


def test_source_and_schema(source):
    config, real = source
    assert len(real) == 569
    assert real.shape[1] == 31
    assert real.columns.tolist() == lab5.FEATURES + [lab5.TARGET]
    assert set(real[lab5.TARGET]) == {0, 1}
    assert lab5.file_hash(lab5.ROOT / config.data_path) == lab5.DATA_SHA256


def test_similar_statistics(source):
    config, real = source
    similar = lab5.generate("similar", config, real)
    results = lab5.compare("similar", real, similar, config)
    values = [r for r in results if r["feature"] != lab5.TARGET]
    assert len(values) == 30
    assert sum(r["ks"] <= 0.1 or r["psi"] <= 0.1 for r in values) >= 24
    assert np.mean([r["psi"] for r in values]) < 0.1


def test_random_differs_from_reference(source):
    config, real = source
    synthetic = lab5.generate("random", config, real)
    values = lab5.compare("random", real, synthetic, config)
    features = [r for r in values if r["feature"] != lab5.TARGET]
    assert sum(r["psi"] >= 0.2 for r in features) >= 15


@pytest.mark.parametrize("mode", ["similar", "random"])
def test_ranges_classes_and_repeat(source, mode):
    config, real = source
    first = lab5.generate(mode, config, real)
    second = lab5.generate(mode, config, real)
    assert len(first) == config.n_rows
    assert lab5.to_bytes(first) == lab5.to_bytes(second)
    assert set(first.malignant.unique()) == {0, 1}
    assert np.all(first[lab5.FEATURES].to_numpy() >= real[lab5.FEATURES].min().to_numpy())
    assert np.all(first[lab5.FEATURES].to_numpy() <= real[lab5.FEATURES].max().to_numpy())


def test_broken_seed_would_fail_strict_reproducibility(source):
    config, real = source
    first = lab5.to_bytes(lab5.generate("similar", config, real))
    second_config = config.model_copy(update={"seed": config.seed + 1})
    second = lab5.to_bytes(lab5.generate("similar", second_config, real))
    # Негативный контроль: проверка равенства при нарушенном seed ДОЛЖНА провалиться.
    with pytest.raises(AssertionError):
        assert hashlib.sha256(first).digest() == hashlib.sha256(second).digest()


def test_mean_shift_changes_distribution(source):
    config, real = source
    control = lab5.generate("similar", config, real)
    changed = config.model_copy(
        update={"drift": config.drift.model_copy(update={"mean_shift_std": 0.6})}
    )
    altered = lab5.generate("similar", changed, real)
    assert altered["feature_01"].mean() > control["feature_01"].mean() + 0.2


def test_malignant_share_knob(source):
    config, real = source
    changed = config.model_copy(
        update={"drift": config.drift.model_copy(update={"malignant_share": 0.8})}
    )
    altered = lab5.generate("similar", changed, real)
    assert altered.malignant.mean() == pytest.approx(0.8, abs=1 / changed.n_rows)
    assert altered.malignant.mean() > real.malignant.mean()


def test_label_flip_knob(source):
    config, real = source
    before = lab5.generate("similar", config, real)
    changed = config.model_copy(
        update={"drift": config.drift.model_copy(update={"label_flip_fraction": 0.3})}
    )
    after = lab5.generate("similar", changed, real)
    assert np.count_nonzero(before.malignant.to_numpy() != after.malignant.to_numpy()) == round(
        config.n_rows * 0.3
    )


def test_seasonality_knob_changes_feature(source):
    config, real = source
    before = lab5.generate("similar", config, real)
    changed = config.model_copy(
        update={"drift": config.drift.model_copy(update={"seasonal_amplitude": 0.8})}
    )
    after = lab5.generate("similar", changed, real)
    assert np.max(np.abs(before.feature_01 - after.feature_01)) > 1.0
    assert np.array_equal(before.feature_02.to_numpy(), after.feature_02.to_numpy())


def test_valid_modes_and_bad_mode(source):
    config, real = source
    with pytest.raises(ValueError, match="Неизвестный режим"):
        lab5.generate("incorrect", config, real)


def test_psi_and_ks_identical_and_empty():
    values = np.arange(20, dtype=float)
    assert lab5.psi_ks(values, values, 10) == pytest.approx((0, 0), abs=1e-12)
    with pytest.raises(ValueError, match="непустые"):
        lab5.psi_ks(values, [], 10)


def test_bad_source_hash(tmp_path, source):
    config, _ = source
    wrong = tmp_path / "broken.csv"
    wrong.write_text("1,2,3\n", encoding="utf-8")
    changed = config.model_copy(update={"data_path": str(wrong)})
    with pytest.raises(ValueError, match="DATA_HASH_MISMATCH"):
        lab5.real_data(changed)


def test_generate_artifacts_and_verify(tmp_path, source):
    config, _ = source
    artifacts = lab5.run(config, output=tmp_path, register_mlflow=False, check_tests=False)
    expected = [
        "lab5_report.md",
        "generator_config.json",
        "synthetic_metrics.csv",
        "synthetic_similar.csv",
        "synthetic_random.csv",
    ]
    assert all((tmp_path / name).is_file() for name in expected)
    assert len(artifacts["outputs"]) == 2
    assert (
        len(json.loads((tmp_path / "generator_config.json").read_text(encoding="utf-8"))["outputs"])
        == 2
    )
    lab5.verify(config, output=tmp_path)
    (tmp_path / "synthetic_similar.csv").write_bytes(b"corrupt")
    with pytest.raises(AssertionError, match="REPRODUCIBILITY_FAIL"):
        lab5.verify(config, output=tmp_path)


def test_one_mode_run(tmp_path, source):
    config, _ = source
    single = config.model_copy(update={"mode": "random"})
    details = lab5.run(single, output=tmp_path, register_mlflow=False, check_tests=False)
    assert [row["mode"] for row in details["outputs"]] == ["random"]
    assert (tmp_path / "synthetic_random.csv").is_file()
    assert not (tmp_path / "synthetic_similar.csv").exists()


def test_config_and_data_are_not_fabricated(source):
    config, real = source
    assert config.author.strip()
    assert 0 < real.malignant.mean() < 1
    assert all(real[lab5.FEATURES].std() > 0)


def test_mlflow_records_parameters_metrics_and_artifact(tmp_path, source, monkeypatch):
    config, real = source
    data = lab5.generate("similar", config, real)
    scores = lab5.compare("similar", real, data, config)
    path = tmp_path / "similar.csv"
    path.write_bytes(lab5.to_bytes(data))
    calls = []

    class Run:
        info = SimpleNamespace(run_id="synthetic-test-id")

        def __enter__(self):
            return self

        def __exit__(self, _typ, _value, _tb):
            return False

    stub = SimpleNamespace(
        set_tracking_uri=lambda uri: calls.append(("uri", uri)),
        set_experiment=lambda name: calls.append(("experiment", name)),
        start_run=lambda run_name: Run(),
        log_params=lambda params: calls.append(("params", params)),
        log_metrics=lambda metrics: calls.append(("metrics", metrics)),
        log_artifact=lambda filename: calls.append(("artifact", filename)),
    )
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    assert lab5.log_mlflow("similar", config, scores, path) == "synthetic-test-id"
    assert any(key == "params" for key, _ in calls)
    assert any(key == "metrics" for key, _ in calls)
    assert sum(key == "artifact" for key, _ in calls) == 2
