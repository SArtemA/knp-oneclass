import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import KNPBackend, load_model
from knp_oneclass.cli import main


class Framework(unittest.TestCase):
    def test_config_roundtrip(self):
        for name in ("cpu", "altai"):
            self.assertEqual(main(["doctor", "--backend", name]), 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            data = path / "train.csv"
            model = path / "model.npz"
            config = path / "cfg.toml"
            x = np.random.default_rng(75).normal(size=(12, 4))
            x[0, 0] = np.nan
            np.savetxt(data, x, delimiter=",")
            config.write_text('[model]\narchitecture="hybrid"\ntime_steps=24\nmissing="median"\n')
            self.assertEqual(
                main(["train", str(data), "--config", str(config), "--output", str(model)]), 0
            )
            restored = load_model(model)
            self.assertEqual(restored.time_steps, 24)
            np.testing.assert_array_equal(
                KNPBackend("cpu").score(restored, x), KNPBackend().score(restored, x)
            )
