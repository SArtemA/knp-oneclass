import json

import numpy as np
import pytest

from knp_oneclass import (
    AutoML,
    HybridSNN,
    KNPBackend,
    RateEncoder,
    create_model,
    load_model,
    read_config,
    register_model,
)
from knp_oneclass.base import Detector
from knp_oneclass.cli import main


def test_config(tmp_path):
    path = tmp_path / "a.toml"
    path.write_text('[model]\narchitecture="hybrid"\ntime_steps=24\n[automl]\nn_iter=2\n')
    cfg = read_config(path)
    model = create_model(**cfg["model"])
    assert isinstance(model, HybridSNN) and model.time_steps == 24
    assert AutoML(**cfg["automl"]).n_iter == 2
    path = tmp_path / "a.json"
    path.write_text(json.dumps(cfg))
    assert read_config(path) == cfg
    for bad in [
        {"model": {"bad": 1}},
        {"other": {}},
        {"automl": {"n_jobs": 3}},
        {"model": {"backend": "unknown"}},
        {"model": {"architecture": "missing"}},
    ]:
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            read_config(path)


def test_register(tmp_path):
    class Local(Detector):
        def __init__(self, size=4):
            self.size = size

        @classmethod
        def load(cls, path):
            with np.load(path, allow_pickle=False) as f:
                return cls(int(f["size"]))

    register_model("local_test", Local)
    assert create_model("local_test", size=3).size == 3
    with pytest.raises(ValueError):
        register_model("local_test", Local)
    p = tmp_path / "l.npz"
    np.savez(p, kind="local_test", size=7)
    assert load_model(p).size == 7


def test_encoder():
    x = np.array([[0.0, 2.0]])
    np.testing.assert_allclose(RateEncoder([0, 0], [1, 1]).transform(x), [[1, 1 / 1.64]])
    with pytest.raises(ValueError):
        RateEncoder([0, 0], [0, 1])
    with pytest.raises(ValueError):
        RateEncoder([0, 0], [1, 1]).transform([[0]])
    m = HybridSNN(time_steps=24)
    m.weights = 1
    m.reset()
    assert not hasattr(m, "weights") and m.time_steps == 24


def test_diagnostics(monkeypatch, capsys):
    monkeypatch.setenv("KNP_RUNNER", "/nonexistent/runner")
    assert main(["doctor"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]
    with pytest.raises(ValueError):
        KNPBackend("invalid")


def test_invalid_search_settings():
    for kw in [
        dict(n_jobs=True),
        dict(n_iter=0),
        dict(verify_altai="false"),
        dict(architectures=["hybrid", "hybrid"]),
    ]:
        with pytest.raises(ValueError):
            AutoML(**kw).validate()


def test_doctor_rejects_truncated_response(monkeypatch):
    import knp_oneclass.backends as backends

    monkeypatch.setattr(backends, "_runner", lambda: "runner")
    monkeypatch.setattr(backends.Path, "is_file", lambda self: True)
    monkeypatch.setattr(backends, "_run_backend", lambda *args: np.array([0, 11]))
    assert not KNPBackend().doctor()["ok"]
