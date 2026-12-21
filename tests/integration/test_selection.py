import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import BACKEND_ALTAI, BACKEND_CPU, load_model
from knp_oneclass.cli import main


class Selection(unittest.TestCase):
    def test_search(self):
        x = np.random.default_rng(17).normal(size=(22, 8))
        x[-4:] += 6
        with tempfile.TemporaryDirectory() as tmp:
            data, labels, out = [Path(tmp) / n for n in ("x.csv", "y.csv", "m.npz")]
            np.savetxt(data, x, delimiter=",")
            np.savetxt(labels, [1] * 18 + [-1] * 4)
            main(
                [
                    "search",
                    str(data),
                    "--labels",
                    str(labels),
                    "--output",
                    str(out),
                    "--cv",
                    "2",
                    "--grid",
                    '{"n_prototypes":[3],"time_steps":[24,32],"adaptive":[true],"optimization":["balanced"]}',
                ]
            )
            model = load_model(out)
            np.testing.assert_allclose(model.center, np.median(x[:-4], axis=0))
            self.assertTrue(model.adaptive)
            self.assertLessEqual(model.steps, model.time_steps)
            np.testing.assert_array_equal(
                model.score_samples(x, backend=BACKEND_CPU),
                model.score_samples(x, backend=BACKEND_ALTAI),
            )
