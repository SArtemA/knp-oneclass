"""Явное исполнение на KNP, без неявной смены бэкенда."""

from pathlib import Path
from typing import Protocol

import numpy as np

from .oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, _run_backend, _runner


class Backend(Protocol):
    def score(self, model, x: np.ndarray) -> np.ndarray: ...


class KNPBackend:
    def __init__(self, name="altai"):
        if name not in ("altai", "cpu"):
            raise ValueError("Бэкенд: altai или cpu")
        self.name = name
        self.library = BACKEND_ALTAI if name == "altai" else BACKEND_CPU

    def score(self, model, x):
        return model.decision_function(x, backend=self.library)

    def doctor(self):
        result: dict[str, object] = dict(backend=self.name, library=self.library, ok=False)
        try:
            result["runner"] = _runner()
            if not Path(self.library).is_file():
                raise FileNotFoundError(self.library)
            out = _run_backend(
                self.library,
                np.array([[10, 10]], int),
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                12,
                np.array([10]),
            )
            result["scores"] = out.tolist()
            if not np.array_equal(out, [0, 12]):
                raise RuntimeError("Неожиданный отклик контрольной сети")
            result["ok"] = True
        except (OSError, RuntimeError, ValueError) as exc:
            result["error"] = str(exc)
        return result
