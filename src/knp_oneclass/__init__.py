"""Обнаружение аномалий на KNP."""

from pathlib import Path

import numpy as np

from .oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, OneClassSNN
from .population import PopulationSNN

__all__ = ["OneClassSNN", "PopulationSNN", "BACKEND_CPU", "BACKEND_ALTAI", "load_model"]


def load_model(path: str | Path) -> OneClassSNN | PopulationSNN:
    with np.load(path, allow_pickle=False) as archive:
        kind = str(archive.get("kind", "prototype"))
    if kind == "prototype":
        return OneClassSNN.load(path)
    if kind == "population":
        return PopulationSNN.load(path)
    raise ValueError("Неизвестный формат модели")
