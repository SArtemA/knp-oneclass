import numpy as np
import pytest

from knp_oneclass import HybridSNN, OneClassSNN, PopulationSNN


def test_parameters():
    for model in (OneClassSNN(activation_threshold="auto"), PopulationSNN(), HybridSNN()):
        assert type(model)(**model.get_params()).get_params() == model.get_params()
        assert callable(model.score_samples)
        with pytest.raises(ValueError):
            model.set_params(unknown=2)
    m = HybridSNN(backend="cpu", time_steps=32, n_prototypes=3)
    assert m.set_params(time_steps=16).time_steps == 16
    for kw in (
        dict(time_steps=0),
        dict(n_prototypes=10),
        dict(contamination=1),
        dict(backend="bad"),
    ):
        with pytest.raises(ValueError):
            HybridSNN(**kw).fit(np.ones((8, 4)))


class Probe:
    def __init__(self, cut=10):
        self.cut = cut

    def get_params(self):
        return {"cut": self.cut}

    def fit(self, x):
        assert np.all(x[:, 0] < 10)
        self.ids = set(x[:, 0])
        return self

    def predict(self, x):
        assert not self.ids.intersection(x[:, 0])
        return np.where(x[:, 0] < self.cut, 1, -1)


def test_search():
    from knp_oneclass.model_selection import GridSearch, RandomSearch

    x = np.arange(20)[:, None]
    y = np.where(x[:, 0] < 10, 1, -1)
    grid = {"cut": [0, 10, 20]}
    result = GridSearch(Probe(), grid, cv=3).fit(x, y)
    assert result.best_params_ == {"cut": 10}
    assert result.best_score_ == 1
    assert result.best_estimator_.ids == set(range(10))
    assert [r["score"] for r in result.cv_results_] == pytest.approx([5 / 6, 1, 0])
    legacy = GridSearch(Probe(), grid, cv=3, scoring="balanced_accuracy").fit(x, y)
    assert [r["score"] for r in legacy.cv_results_] == [0.5, 1, 0.5]

    def sample():
        return RandomSearch(Probe(), grid, n_iter=2, cv=3).fit(x, y).cv_results_

    assert len(sample()) == 2 and sample() == sample()
    with pytest.raises(ValueError):
        GridSearch(Probe(), grid, cv=3).fit(x[:10])
    with pytest.raises(ValueError):
        GridSearch(Probe(), grid, cv=3).fit(x, y * 0)
    normal = GridSearch(Probe(), grid, cv=3, scoring="normal_calibration").fit(x[:10])
    assert normal.best_params_["cut"] == 10


def test_cli_search(tmp_path, capsys):
    from knp_oneclass.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["search", "--help"])
    assert exc.value.code == 0 and "--labels" in capsys.readouterr().out


def test_adaptive():
    m = HybridSNN(adaptive=True)
    x = np.random.default_rng(42).normal(size=(30, 8))
    x[:, 0] = 1
    m.center = np.median(x, axis=0)
    m.scale = np.maximum(1e-8, x.std(0))
    width = m._learn_width(x)
    assert np.all(np.isfinite(width)) and np.all(width > 0)
    assert width.std() > 0
