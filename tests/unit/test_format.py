import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from knp_oneclass import BACKEND_CPU, OneClassSNN, PopulationSNN, load_model
from knp_oneclass.oneclass_snn import _run_backend


class FormatTests(unittest.TestCase):
    @patch.dict("os.environ", KNP_BATCH="32", KNP_REFERENCE="0")
    @patch("knp_oneclass.oneclass_snn._runner", return_value="runner")
    @patch("subprocess.run")
    def test_runner_step_budget(self, run, runner):
        run.return_value.returncode = 0
        run.return_value.stdout = b"KNP_SCORE 1\n" * 4
        weights = np.ones((1, 320), dtype=int)
        _run_backend(BACKEND_CPU, weights, np.zeros((4, 320)), 50_000, 1)
        header = np.frombuffer(run.call_args.kwargs["input"], dtype="<u4", count=6)
        self.assertEqual(header[-1], 2)

    @patch.dict("os.environ", KNP_REFERENCE="0", KNP_BATCH="32")
    @patch("knp_oneclass.oneclass_snn._runner", return_value="runner")
    @patch("subprocess.run")
    def test_single_sample_over_step_budget(self, run, runner):
        with self.assertRaises(ValueError):
            _run_backend(BACKEND_CPU, np.ones((1, 640), dtype=int), np.zeros((1, 640)), 50_001, 1)
        run.assert_not_called()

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
