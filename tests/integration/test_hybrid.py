import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_ALTAI, BACKEND_CPU, HybridSNN, load_model
from knp_oneclass.oneclass_snn import _run_backend


class HybridTests(unittest.TestCase):
    def test_accumulator_headroom(self):
        x = np.random.default_rng(12).normal(size=(12, 64))
        m = HybridSNN().fit(x)
        self.assertTrue(np.all(m.levels + m.weights.sum(1) <= 32767))
        np.testing.assert_array_equal(m.decision_function(x), m.decision_function(x, BACKEND_CPU))

    def test_fusion(self):
        # Both hidden neurons fire once at t=0. Neither alone can cross threshold 2.
        for backend in (BACKEND_CPU, BACKEND_ALTAI):
            x = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]) / 8
            scores = _run_backend(
                backend, np.eye(2, dtype=int) * 100, x, 8, np.array([100, 100]), fusion=True
            )
            np.testing.assert_array_equal(scores, [1, 0, 0, 0])

    def test_reload_and_permutation(self):
        x = np.random.default_rng(42).normal(size=(34, 9))
        m = HybridSNN().fit(x)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.npz"
            m.save(p)
            copy = load_model(p)
            self.assertIsInstance(copy, HybridSNN)
            np.testing.assert_array_equal(
                copy.decision_function(x[::-1]), m.decision_function(x, BACKEND_CPU)[::-1]
            )
