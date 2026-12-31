import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_ALTAI, BACKEND_CPU, load_model
from knp_oneclass.cli import main


class Calibration(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            train, val, labels, m, c = [
                str(Path(d) / name) for name in ["train.csv", "val.csv", "y.csv", "m.npz", "c.npz"]
            ]
            x = np.random.default_rng(9).normal(size=(20, 85))
            x[0, 2] = np.nan
            x[16:] += 5
            np.savetxt(train, x[:12], delimiter=",")
            np.savetxt(val, x[12:], delimiter=",")
            np.savetxt(labels, [1] * 4 + [-1] * 4)
            main(
                [
                    "train",
                    train,
                    "--architecture",
                    "population",
                    "--missing",
                    "median",
                    "--output",
                    m,
                ]
            )
            main(["calibrate", val, "--labels", labels, "--model", m, "--output", c])
            model = load_model(c)
            np.testing.assert_array_equal(model.center, np.nanmedian(x[:12], axis=0))
            a = model.decision_function(x, BACKEND_CPU)
            b = model.decision_function(x, BACKEND_ALTAI)
            np.testing.assert_array_equal(a, b)
            self.assertTrue((model.predict(x[12:], BACKEND_CPU) == [1] * 4 + [-1] * 4).all())
