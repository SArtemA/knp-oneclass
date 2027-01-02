import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_ALTAI, BACKEND_CPU, load_model
from knp_oneclass.cli import main


class Auto(unittest.TestCase):
    def test_auto(self):
        x = np.random.default_rng(7).normal(size=(32, 6))
        x[16:20] += 4
        x[24:28] += 4
        with tempfile.TemporaryDirectory() as d:
            t, c, v, y, m = [
                str(Path(d) / f) for f in ("t.csv", "c.csv", "v.csv", "y.csv", "m.npz")
            ]
            for path, a in [(t, x[:12]), (c, x[12:20]), (v, x[20:28]), (y, [1] * 4 + [-1] * 4)]:
                np.savetxt(path, a, delimiter=",")
            main(
                [
                    "automl",
                    "--verify-altai",
                    t,
                    "--calibration",
                    c,
                    "--validation",
                    v,
                    "--cal-labels",
                    y,
                    "--val-labels",
                    y,
                    "--output",
                    m,
                    "--n-iter",
                    "5",
                    "--jobs",
                    "2",
                ]
            )
            model = load_model(m)
            np.testing.assert_array_equal(
                model.score_samples(x[28:], backend=BACKEND_CPU),
                model.score_samples(x[28:], backend=BACKEND_ALTAI),
            )
