"""Сверка всех откликов, включая последнюю неполную пачку."""

import unittest
from time import perf_counter

import numpy as np

from knp_oneclass.oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, _run_backend
from knp_oneclass.simulation import simulate


class TestSimulation(unittest.TestCase):
    def test_parity(self):
        rng = np.random.default_rng(42)
        for mode in ("scalar", "vector", "fusion"):
            fusion = mode == "fusion"
            w = rng.integers(0, 120, (6, 8))
            levels = 450 if mode == "scalar" else np.arange(250, 850, 100)
            x = rng.random((37, 8))
            x[0] = 0
            x[1] = 1
            x[2] = 0.1249996
            x[31:34] = x[:3]
            for backend in (BACKEND_CPU, BACKEND_ALTAI):
                with self.subTest(mode=mode, backend=backend):
                    start = perf_counter()
                    expected = simulate(
                        w,
                        x,
                        12,
                        levels,
                        fusion=fusion,
                        legacy_cpu=mode == "scalar" and backend == BACKEND_CPU,
                    )
                    mid = perf_counter()
                    actual = _run_backend(backend, w, x, 12, levels, fusion=fusion)
                    elapsed = perf_counter() - mid
                    print(
                        mode,
                        backend,
                        len(x),
                        "diff",
                        np.count_nonzero(expected != actual),
                        "spikes",
                        int(actual.sum()),
                        "numpy_s",
                        round(mid - start, 6),
                        "runner_s",
                        round(elapsed, 4),
                        flush=True,
                    )
                    np.testing.assert_array_equal(expected, actual)
