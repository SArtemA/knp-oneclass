"""Кодировщики частот V2 и V3. Вход — матрица после обработки пропусков."""

from typing import Protocol

import numpy as np


class Encoder(Protocol):
    def transform(self, x: np.ndarray) -> np.ndarray: ...


class RateEncoder:
    def __init__(self, center, scale, *, width=None):
        self.center = np.asarray(center, float)
        self.scale = np.asarray(scale, float)
        self.width = None if width is None else np.asarray(width, float)
        if self.center.ndim != 1 or not self.center.size or not np.isfinite(self.center).all():
            raise ValueError("Проверьте центр")
        for a in (self.scale, self.width):
            if a is not None and (
                a.shape != self.center.shape or not np.isfinite(a).all() or (a <= 0).any()
            ):
                raise ValueError("Проверьте масштаб и ширину")

    def transform(self, x):
        a = np.asarray(x, float)
        if a.ndim != 2 or not len(a) or a.shape[1] != len(self.center) or not np.isfinite(a).all():
            raise ValueError("Проверьте матрицу признаков")
        if self.width is None:
            z = np.minimum(abs(a - self.center) / self.scale, 100.0)
            return 1.0 / (1.0 + (z / 2.5) ** 2)
        z = np.clip((a - self.center) / self.scale, -30, 30)
        signed = np.tanh(z / 3)
        direction = np.c_[1 + signed, 1 - signed]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return np.c_[direction, 1 / (1 + (z / self.width) ** 2)]
