import tempfile
import unittest

import numpy as np
from compare_digits import tuned_split
from sklearn.datasets import load_digits


class Sweep(unittest.TestCase):
    def test_protocol(self):
        import importlib.util

        self.assertIsNotNone(importlib.util.find_spec("all_digits"))
        from all_digits import partition

        y = load_digits().target
        for d in range(10):
            tr, val, te = partition(y, d)
            self.assertTrue(np.all(y[tr] == d))
            np.testing.assert_array_equal(np.sort(np.r_[tr, val, te]), np.arange(len(y)))
            self.assertEqual(set(y[te]), set(range(10)))
            if d == 0:
                for a, b in zip((tr, val, te), tuned_split(y), strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_backends(self):
        import all_digits as a

        self.assertTrue(hasattr(a, "evaluate"))
        x, y = load_digits(return_X_y=True)
        tr, _, te = a.partition(y, 3)
        tiny = np.r_[te[y[te] == 3][:2], te[y[te] != 3][:2]]
        with tempfile.TemporaryDirectory() as tmp:
            rows = a.evaluate(3, x, y, tr, tiny, a.Path(tmp))
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["n"], 4)
                self.assertEqual(row["accuracy"], 1 - (row["fp"] + row["fn"]) / 4)
            self.assertEqual([r["diff"] for r in rows[:2]], [0, 0])
            self.assertTrue(hasattr(a, "report"))
            with self.assertRaises(ValueError):
                a.report(rows, a.Path(tmp))

    def test_parallel(self):
        import all_digits as a

        x, y = load_digits(return_X_y=True)
        tr, _, te = a.partition(y, 0)
        m = a.make_model(True).fit(x[tr])
        sample = x[np.r_[te[y[te] == 0][:3], te[y[te] != 0][:6]]]
        for backend in (a.knp.BACKEND_CPU, a.knp.BACKEND_ALTAI):
            start = a.time.monotonic()
            serial = m.decision_function(sample, backend)
            mid = a.time.monotonic()
            concurrent = a.parallel(m, sample, backend)
            print(backend, "serial, parallel seconds:", mid - start, a.time.monotonic() - mid)
            np.testing.assert_array_equal(serial, concurrent)
        with self.assertRaises(ValueError):
            m.decision_function(sample[:, :-1])
        with self.assertRaises(ValueError):
            m.fit(np.zeros((10, 4)))


if __name__ == "__main__":
    unittest.main()
