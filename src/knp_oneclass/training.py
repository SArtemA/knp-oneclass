"""Опциональные тензорные операции обучения. KNP для них не нужен."""

from importlib import import_module

import numpy as np


def validate_device(device, batch_size):
    if (
        device not in ("numpy", "cpu", "cuda", "auto")
        or type(batch_size) is not int
        or batch_size < 1
    ):
        raise ValueError("device: numpy/cpu/cuda/auto; batch_size — положительное целое")


def training_backend(device, batch_size):
    validate_device(device, batch_size)
    if device == "numpy":
        return "numpy"
    return TorchTraining(device, batch_size)


class TorchTraining:
    def __init__(self, device, batch_size):
        try:
            self.t = import_module("torch")
        except ImportError as exc:
            raise RuntimeError("Установите PyTorch или выберите device=numpy") from exc
        if device == "auto":
            device = "cuda" if self.t.cuda.is_available() else "cpu"
        if device == "cuda" and not self.t.cuda.is_available():
            raise RuntimeError("CUDA недоступна для PyTorch")
        self.device = device
        self.batch_size = batch_size

    def tensor(self, a):
        return self.t.as_tensor(np.ascontiguousarray(a), dtype=self.t.float64, device=self.device)

    def centers(self, x, initial, *, directional):
        # Суммы за эпоху: границы пачек не меняют правило обновления центров.
        t = self.t
        centers = self.tensor(initial)
        size = min(self.batch_size, max(1, 2_000_000 // (len(initial) * x.shape[1])))
        for _ in range(20 if directional else 25):
            sums = t.zeros_like(centers)
            counts = t.zeros_like(centers[:, :1])
            for start in range(0, len(x), size):
                rows = self.tensor(x[start : start + size])
                if directional:
                    labels = (rows @ centers.T).argmax(1)
                else:
                    labels = (rows[:, None, :] - centers).square().sum(2).argmin(1)
                membership = (
                    labels[:, None] == t.arange(len(initial), device=self.device)
                ).double()
                sums += membership.T @ rows
                counts += membership.sum(0)[:, None]
            avg = sums / counts.clamp_min(1)
            if directional:
                avg = avg / t.linalg.vector_norm(avg, dim=1, keepdim=True).clamp_min(1e-30)
            centers = t.where(counts > 0, avg, centers)
        return centers.cpu().numpy()

    def charge(self, rates, steps, weights):
        w = self.tensor(weights)
        output = np.empty((len(rates), len(weights)))
        for i in range(0, len(rates), self.batch_size):
            chunk = self.tensor(rates[i : i + self.batch_size])
            output[i : i + self.batch_size] = (
                (self.t.floor(chunk * steps + 0.5) @ w.T).cpu().numpy()
            )
        return output

    def batch(self, w, counts, steps, levels, fusion, legacy_cpu):
        # Целые суммы точно представимы в float64; CUDA не требует целочисленного GEMM.
        t = self.t
        weights = self.tensor(w)
        h = self.tensor(levels)
        events = t.as_tensor(counts, device=self.device)
        phase = t.full_like(events, steps - 1)
        v = t.zeros((len(counts), len(w)), device=self.device, dtype=t.float64)
        scores = t.zeros(len(counts), device=self.device, dtype=t.int64)
        out = t.zeros((len(counts), 3), device=self.device, dtype=t.int64)
        limits = t.tensor([2, 4, 6], device=self.device)
        for _ in range(steps - int(legacy_cpu)):
            phase += events
            fire = phase >= steps
            phase -= fire.long() * steps
            v += fire.double() @ weights.T
            active = v >= h
            v.masked_fill_(active, 0)
            if fusion:
                out += active.sum(1, keepdim=True)
                active = out >= limits
                out.masked_fill_(active, 0)
            scores += active.sum(1)
        return scores.cpu().numpy()
