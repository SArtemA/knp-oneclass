import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from knp_oneclass import BACKEND_CPU, OneClassSNN, PopulationSNN, load_model
from knp_oneclass.cli import main


class API(unittest.TestCase):
    def test_missing_binary(self):
        with patch.dict("os.environ", KNP_RUNNER="/does/not/exist"):
            with self.assertRaisesRegex(FileNotFoundError, "KNP_RUNNER"):
                OneClassSNN(2).fit(np.arange(24).reshape(8, 3), backend=BACKEND_CPU)

    def test_invalid(self):
        for m in (OneClassSNN(), PopulationSNN()):
            for x in ([], [[float("nan")]] * 10, [[1, 2]]):
                with self.assertRaises(ValueError):
                    m.fit(x)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.csv"
            f.write_text("a,b\n1,2\n")
            with self.assertRaises(SystemExit):
                main(["train", str(f), "--output", str(f) + ".npz"])

    def test_unknown_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.npz"
            np.savez(path, kind="other")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_serialization(self):
        # Isolate file format from the KNP runtime. No synthetic inference results.
        m = PopulationSNN()
        m.weights = np.ones((2, 3), int)
        m.levels = np.array([2, 3])
        m.steps = 32
        m.center = np.zeros(3)
        m.scale = np.ones(3)
        m.cut = 2
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "v2.npz"
            m.save(path)
            restored = load_model(path)
            self.assertIsInstance(restored, PopulationSNN)
            np.testing.assert_array_equal(restored.levels, m.levels)
            np.testing.assert_array_equal(restored._encode([[1, 2, 3]]), m._encode([[1, 2, 3]]))
