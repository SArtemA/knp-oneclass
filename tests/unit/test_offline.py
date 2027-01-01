import numpy as np
import pytest

from knp_oneclass import create_model, load_model


@pytest.mark.parametrize("name", ["prototype", "population", "hybrid"])
def test_offline(name, tmp_path, monkeypatch):
    monkeypatch.setenv("KNP_RUNNER", str(tmp_path / "absent"))
    x = np.random.default_rng(12).normal(size=(60, 8))
    m = create_model(name).fit(x[:40])
    if name != "prototype":
        m.calibrate(x[40:50], target_fpr=0.2)
    path = tmp_path / "model.npz"
    m.save(path)
    np.testing.assert_array_equal(
        load_model(path).predict(x[50:], backend="numpy"), m.predict(x[50:], backend="numpy")
    )
    with pytest.raises(FileNotFoundError):
        m.predict(x[50:])


@pytest.mark.parametrize("method", ["auto", "grid", "random"])
def test_selection_offline(method, tmp_path, monkeypatch):
    from knp_oneclass import AutoML, HybridSNN
    from knp_oneclass.model_selection import GridSearch, RandomSearch

    monkeypatch.setenv("KNP_RUNNER", str(tmp_path / "absent"))
    x = np.random.default_rng(45).normal(size=(60, 8))
    if method == "auto":
        opt = AutoML(n_iter=4).fit(x[:30], x[30:45], x[45:])
    else:
        cls = GridSearch if method == "grid" else RandomSearch
        opt = cls(HybridSNN(), {"n_prototypes": [2, 3]}, cv=2, scoring="normal_calibration").fit(x)
    assert np.isfinite(opt.best_score_)


def test_cli_offline(tmp_path, monkeypatch):
    from knp_oneclass.cli import main

    monkeypatch.setenv("KNP_RUNNER", str(tmp_path / "absent"))
    paths = [str(tmp_path / f"{i}.csv") for i in range(3)]
    rng = np.random.default_rng(10)
    for p in paths:
        np.savetxt(p, rng.normal(size=(32, 8)), delimiter=",")
    for cmd, opts in [
        (
            "automl",
            [
                "--no-verify-altai",
                "--calibration",
                paths[1],
                "--validation",
                paths[2],
                "--n-iter",
                "3",
            ],
        ),
        ("search", ["--grid", '{"n_prototypes":[3]}']),
    ]:
        out = str(tmp_path / f"{cmd}.npz")
        assert main([cmd, paths[0], *opts, "--output", out]) == 0
        assert load_model(out).threshold_ > 0
