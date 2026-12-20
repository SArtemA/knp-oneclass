import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_CPU, OneClassSNN, PopulationSNN, load_model
from knp_oneclass.oneclass_snn import _run_backend


class FormatTests(unittest.TestCase):
    def test_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model.npz"
            np.savez(p, weights=np.array([[1, 2]]), act=100, steps=12, x_offset=-1.0, threshold=3.0)
            model = load_model(p)
            self.assertIsInstance(model, OneClassSNN)
            self.assertEqual(model.threshold_, 3.0)
            np.testing.assert_allclose(model._to_unit([[2, 3]]), [[0.6, 0.8]])

    def test_invalid_streams(self):
        for samples, act in [
            ([[1, 1]], 0),
            ([[1, 1]], 65536),
            ([[1, 1]], [1, 2]),
            ([[np.nan, 1]], 1),
            ([[2, 1]], 1),
            ([[0]], 1),
        ]:
            with self.assertRaises(ValueError):
                _run_backend(BACKEND_CPU, np.array([[2, 3]]), np.asarray(samples), 32, act)

    def test_before_fit(self):
        for model in [PopulationSNN(), OneClassSNN()]:
            with self.assertRaisesRegex(ValueError, "fit"):
                model.predict([[1, 2]])

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            OneClassSNN().fit(np.ones((8, 4)))
