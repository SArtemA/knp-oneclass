import os
import tempfile
import time
import unittest

import numpy as np
from sklearn.datasets import load_digits

from knp_oneclass.oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, OneClassSNN, _reference


class Equivalence(unittest.TestCase):
    def test_batches(self):
        X, y = load_digits(return_X_y=True)
        x = X[[0, 1, 3, 0, 6, 8, 5, 7, 0]].copy()
        x[1] = 0
        for act in (4000, 7000):
            m = OneClassSNN(6, activation_threshold=act).fit(X[y == 0][:120])
            n = m._to_unit(x)
            for backend in (BACKEND_CPU, BACKEND_ALTAI):
                start = time.monotonic()
                ref = _reference(backend, m.weights_int_, n, m.steps, act)
                mid = time.monotonic()
                candidate = m.decision_function(x, backend)
                print(
                    backend,
                    act,
                    ref,
                    candidate,
                    "seconds",
                    mid - start,
                    time.monotonic() - mid,
                    flush=True,
                )
                np.testing.assert_array_equal(candidate, ref)
                np.testing.assert_array_equal(m.decision_function(x[::-1], backend), ref[::-1])

    def test_boundary(self):
        from unittest.mock import patch

        X, y = load_digits(return_X_y=True)
        for act in (4000, 7000):
            m = OneClassSNN(6, activation_threshold=act).fit(X[y == 0][:120])
            with patch.dict(os.environ, KNP_BATCH="64"):
                cpu = _reference(BACKEND_CPU, m.weights_int_, m._to_unit(X[:129]), m.steps, act)
                np.testing.assert_array_equal(m.decision_function(X[:129]), cpu)

    def test_auto(self):
        X, y = load_digits(return_X_y=True)
        for d in range(10):
            m = OneClassSNN(6, activation_threshold="auto").fit(X[y == d][:120])
            self.assertGreater(m.threshold_, 0)
            with tempfile.TemporaryDirectory() as wd:
                path = os.path.join(wd, "m.npz")
                m.save(path)
                copy = OneClassSNN.load(path)
                np.testing.assert_array_equal(
                    m.predict(X[:5], BACKEND_CPU), copy.predict(X[:5], BACKEND_CPU)
                )
