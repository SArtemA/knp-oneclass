import unittest

import numpy as np

from knp_oneclass.oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, _run_backend
from knp_oneclass.population import PopulationSNN


class Tests(unittest.TestCase):
    def test_last_event(self):
        for b in (BACKEND_CPU, BACKEND_ALTAI):
            score = _run_backend(b, np.array([[100]]), np.ones((1, 1)), 16, np.array([100]))
            np.testing.assert_array_equal(score, [16])

    def test_thresholds(self):
        x = np.random.default_rng(2).uniform(0, 0.8, (35, 8))
        w = np.array([[100, 0, 50, 0, 40, 0, 30, 0], [0, 100, 0, 50, 0, 40, 0, 30]])
        h = np.array([440, 1320])
        ref = sum(_run_backend(BACKEND_CPU, w[i : i + 1], x, 32, int(h[i])) for i in range(2))
        for b in (BACKEND_CPU, BACKEND_ALTAI):
            np.testing.assert_array_equal(_run_backend(b, w, x, 32, h), ref)
            np.testing.assert_array_equal(
                _run_backend(b, w, x, 32, 440), _run_backend(b, w, x, 32, np.array([440, 440]))
            )
        with self.assertRaises(ValueError):
            _run_backend(BACKEND_CPU, w, x, 32, np.array([1]))

    def test_fit(self):
        x = np.random.default_rng(3).normal(size=(80, 12))
        m = PopulationSNN().fit(x)
        self.assertGreater(m.cut, 0)
        self.assertLess(np.count_nonzero(m.weights), m.weights.size)
        self.assertGreater(len(np.unique(m.levels)), 1)
        np.testing.assert_array_equal(
            m.decision_function(x[:5]), m.decision_function(x[:5], BACKEND_CPU)
        )
        with self.assertRaises(ValueError):
            m.decision_function(x[:, :5])
        with self.assertRaises(ValueError):
            m.fit(x[:1])
