import numpy as np
import pytest

from knp_oneclass import AutoML
from knp_oneclass.automl import BayesianSearch


def test_budget():
    x = np.eye(8)

    def order():
        seen = []
        for batch in BayesianSearch().batches(x, seen, 7, 2, 42):
            seen.extend((j, j / 8) for j in batch)
        return [i for i, _ in seen]

    assert order() == order() and len(set(order())) == 7


def test_selection(monkeypatch):
    from knp_oneclass import HybridSNN, PopulationSNN

    x = np.arange(32).reshape(16, 2)

    def fit(self, a):
        np.testing.assert_array_equal(a, x[:8])
        self.steps = 24
        return self

    def score(self, a, backend):
        assert a[0, 0] in (16, 24)
        return np.array([1, 2, 4, 5]) if isinstance(self, HybridSNN) else np.ones(4)

    for cls in (HybridSNN, PopulationSNN):
        monkeypatch.setattr(cls, "fit", fit)
        monkeypatch.setattr(cls, "decision_function", score)
    y = [-1, -1, 1, 1]
    search = AutoML(architectures=("population", "hybrid"), n_iter=4, n_jobs=2).fit(
        x[:8], x[8:12], x[12:], y, y
    )
    assert search.best_score_ == 1 and search.best_estimator_.threshold_ == 3
    assert search.best_params_["architecture"] == "hybrid"
    assert len(search.results_) == 4
    with pytest.raises(ValueError):
        AutoML().fit(x[:8], x[8:12], x[8:12], y, y)
    with pytest.raises(ValueError):
        AutoML().fit(x[:8], x[8:12], x[12:], y, None)
