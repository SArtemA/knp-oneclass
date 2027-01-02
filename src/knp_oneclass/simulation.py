"""Независимая симуляция возбуждающих сетей KNP OneClass."""

import numpy as np


def spike_counts(samples, steps):
    """Кодирование runner с округлением до шести знаков."""
    values = np.round(samples, 6)
    ties = np.abs(samples * 1e6 - np.floor(samples * 1e6) - 0.5) < 1e-8
    if ties.any():
        values[ties] = [float(f"{v:.6f}") for v in samples[ties]]
    return np.floor(values * steps + 0.5).astype("<u2")


def simulate(weights, samples, steps, levels, *, fusion=False, legacy_cpu=False, trainer=None):
    """Сумма выходных спайков по образцам. legacy_cpu — короткое окно V1."""
    x, w, h = map(np.asarray, (samples, weights, levels))
    if (
        x.ndim != 2
        or not x.size
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.any((x < 0) | (x > 1))
        or w.ndim != 2
        or not w.size
        or w.shape[1] != x.shape[1]
        or w.dtype.kind not in "iu"
        or np.any((w < 0) | (w > 255))
        or h.shape not in ((), (len(w),))
        or h.dtype.kind not in "iu"
        or np.any((h < 1) | (h > 65535))
        or not isinstance(steps, (int, np.integer))
        or isinstance(steps, bool)
        or not 1 <= steps <= 65535
        or (fusion and h.ndim == 0)
        or (legacy_cpu and h.ndim != 0)
        or x.shape[1] > 2048
        or len(w) + 3 * int(fusion) > 192
        or x.shape[1] * int(steps) > 32_000_000
    ):
        raise ValueError("Недопустимые параметры возбуждающей сети")
    steps = int(steps)
    w = w.astype(np.int32, copy=False)
    result = np.empty(len(x), dtype=np.int64)
    batch = trainer.batch if trainer is not None else _batch
    size = trainer.batch_size if trainer is not None else 256
    # Keep float32 rounding at half-spike boundaries consistent with the runner.
    dtype = np.float32 if x.dtype == np.float32 else float
    for i in range(0, len(x), size):
        counts = spike_counts(x[i : i + size].astype(dtype, copy=False), steps).astype(np.int64)
        result[i : i + size] = batch(w, counts, steps, h, fusion, legacy_cpu)
    return result


def _batch(w, counts, steps, levels, fusion, legacy_cpu):
    voltage = np.zeros((len(counts), len(w)), dtype=np.int32)
    scores = np.zeros(len(counts), dtype=np.int64)
    # j*steps//count == t iff the cumulative ceil increases at t.
    phase = np.full_like(counts, steps - 1)
    # Unit delays cancel when all pending output spikes are collected.
    readout = np.zeros((len(counts), 3), dtype=np.int32)
    for _ in range(steps - int(legacy_cpu)):
        phase += counts
        active = phase >= steps
        phase[active] -= steps
        voltage += active @ w.T
        fired = voltage >= levels
        voltage[fired] = 0
        if fusion:
            readout += fired.sum(axis=1, keepdims=True).astype(np.int32)
            fired = readout >= [2, 4, 6]
            readout[fired] = 0
        scores += fired.sum(axis=1)
    return scores
