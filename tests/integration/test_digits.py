import importlib.util
import unittest

import numpy as np


class DigitsTest(unittest.TestCase):
    def test_split(self):
        self.assertIsNotNone(importlib.util.find_spec("compare_digits"))
        from compare_digits import split

        y = np.repeat(np.arange(10), 10)
        train, test = split(y)
        self.assertEqual(len(train), 7)
        self.assertTrue(np.all(y[train] == 0))
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(y)))
        np.testing.assert_array_equal(train, split(y)[0])

    def test_tuned_validation(self):
        import compare_digits as bench
        from sklearn.datasets import load_digits
        from sklearn.metrics import balanced_accuracy_score

        from knp_oneclass.oneclass_snn import BACKEND_CPU

        self.assertTrue(hasattr(bench, "tuned_split"))
        x, y = load_digits(return_X_y=True)
        tr, val, test = bench.tuned_split(y)
        np.testing.assert_array_equal(np.sort(np.r_[tr, val, test]), np.arange(len(y)))
        np.testing.assert_array_equal(tr, bench.split(y)[0])
        self.assertEqual((len(val), len(test)), (552, 1121))
        m = bench.make_model(True).fit(x[tr])
        pred = m.predict(x[val], BACKEND_CPU)
        self.assertGreater(balanced_accuracy_score(y[val] == 0, pred == 1), 0.95)
        self.assertEqual(bench.make_model(False).activation_threshold, 4000)

    def test_errors(self):
        import compare_digits as bench

        self.assertTrue(hasattr(bench, "errors"))
        self.assertEqual(
            bench.errors(np.array([0, 0, 1, 2, 3]), np.array([1, -1, 1, 1, -1])), (1, 2)
        )


if __name__ == "__main__":
    unittest.main()
