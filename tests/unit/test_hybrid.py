import unittest
from unittest.mock import patch

import numpy as np

from knp_oneclass import HybridSNN


class HybridInputs(unittest.TestCase):
    @patch("knp_oneclass.hybrid._run_backend")
    def test_failed_refit_preserves_calibrated_model(self, backend):
        x = np.arange(24).reshape(8, 3)
        scores = np.arange(2, 10)
        backend.side_effect = [scores, np.zeros(8), scores]
        model = HybridSNN()
        self.assertIs(model.fit(x), model)
        with self.assertRaisesRegex(ValueError, "калибровке"):
            model.fit(np.ones((8, 4)))
        np.testing.assert_array_equal(model.predict(x), np.ones(8))
        for before, after in zip(
            backend.call_args_list[0].args[1:], backend.call_args.args[1:], strict=True
        ):
            np.testing.assert_array_equal(before, after)

    def test_invalid(self):
        for x in (np.zeros((5, 9)), np.full((10, 3), np.nan), np.ones((12, 1))):
            with self.assertRaises(ValueError):
                HybridSNN().fit(x)

    def test_untrained(self):
        with self.assertRaises(ValueError):
            HybridSNN().predict([[1, 2]])
