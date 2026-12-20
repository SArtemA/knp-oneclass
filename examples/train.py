"""Пример с собственным CSV без заголовка, не менее 8 строк нормы."""

import sys
from pathlib import Path

import numpy as np

from knp_oneclass import OneClassSNN, load_model


def main() -> None:
    normal = np.loadtxt(sys.argv[1], delimiter=",", ndmin=2)
    samples = np.loadtxt(sys.argv[2], delimiter=",", ndmin=2)
    path = Path("trained.npz")
    if path.exists():
        raise FileExistsError(path)
    OneClassSNN(activation_threshold="auto").fit(normal).save(path)
    print(load_model(path).predict(samples))


if __name__ == "__main__":
    main()
