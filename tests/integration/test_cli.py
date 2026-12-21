import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_CPU, load_model
from knp_oneclass.cli import main


class Console(unittest.TestCase):
    def test_train_predict(self):
        x = np.random.default_rng(42).normal(size=(30, 8))
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "x.csv"
            np.savetxt(data, x, delimiter=",")
            for arch in ("prototype", "population", "hybrid"):
                model = Path(d) / (arch + ".npz")
                result = Path(d) / (arch + ".csv")
                self.assertEqual(
                    main(["train", str(data), "--architecture", arch, "--output", str(model)]), 0
                )
                self.assertEqual(
                    main(["predict", str(data), "--model", str(model), "--output", str(result)]), 0
                )
                actual = np.loadtxt(result, skiprows=1, delimiter=",")
                estimator = load_model(model)
                np.testing.assert_array_equal(actual[:, 0], estimator.predict(x, BACKEND_CPU))
                np.testing.assert_array_equal(
                    actual[:, 1], estimator.decision_function(x, BACKEND_CPU)
                )
