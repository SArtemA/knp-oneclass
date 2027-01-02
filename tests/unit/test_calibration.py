from unittest.mock import patch

import numpy as np
import pytest

from knp_oneclass import HybridSNN, PopulationSNN, load_model
from knp_oneclass.calibration import choose_cut


def test_choose_cut_accepts_exact_decimal_fpr():
    scores = np.array([0] * 29 + [1] * 71)
    assert choose_cut(scores, None, 0.29) == 1


def test_headroom():
    with patch("knp_oneclass.population._run_backend", return_value=np.ones(7)):
        model = PopulationSNN().fit(np.ones((7, 170)))
    assert max(model.weights.sum(1) + model.levels) <= 32767


@pytest.mark.parametrize("cls", [PopulationSNN, HybridSNN])
def test_missing_and_cut(cls, tmp_path):
    x = np.arange(24, dtype=float).reshape(8, 3)
    x[0, 0] = np.nan
    m = cls(missing="median")
    with patch.object(cls, "decision_function", return_value=np.arange(8) + 1):
        m.fit(x)
    np.testing.assert_array_equal(m.center, np.nanmedian(x, axis=0))
    a = x.copy()
    a[0, 0] = m.center[0]
    np.testing.assert_array_equal(m._encode(a), m._encode(x))
    with patch.object(cls, "decision_function", return_value=np.array([1, 4, 4, 7])):
        m.calibrate(a[:4], [-1, -1, 1, 1], objective="balanced_accuracy")
        assert m.threshold_ == 2  # 2 and 5 tie; 2 has fewer false alarms
        m.calibrate(a[:4], target_fpr=0.25)
        assert m.threshold_ == 4
        with pytest.raises(ValueError):
            m.calibrate(a[:4], [1] * 4)
    path = tmp_path / "m.npz"
    m.save(path)
    copy = load_model(path)
    assert copy.threshold_ == 4 and copy.missing == "median"
    np.testing.assert_array_equal(m._encode(x), copy._encode(x))
    with pytest.raises(ValueError):
        cls().fit(x)
    with pytest.raises(ValueError):
        m.fit(np.full((8, 3), np.nan))
