"""Сверка переноса с сохранёнными откликами offline_htru2, запуск с хоста."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from knp_oneclass import inspect_model


def main(root, image):
    models = root / "portable05-c"
    ref = root / "offline05-b"
    x = np.load(ref / "probe.npy")
    rows = [",".join(map(str, row)) + "\n" for row in x]
    total = 0
    for tag in ("V1", "V2", "V3", "AutoML"):
        name = tag + ".knpmodel"
        info = inspect_model(models / name)
        expected = np.load(ref / (tag + ".npy"))
        cut = info["calibration"]["threshold"]
        args = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--cpus",
            "1",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{models.resolve()}:/models:ro",
            image,
            "/models/" + name,
            "--batch",
            "8",
        ]
        t = time.perf_counter()
        p = subprocess.run(args, input="".join(rows), capture_output=True, text=True, timeout=120)
        if p.returncode:
            raise RuntimeError(p.stderr[-500:])
        got = np.array([list(map(int, r.split(","))) for r in p.stdout.splitlines()])
        np.testing.assert_array_equal(got[:, 1], expected)
        np.testing.assert_array_equal(got[:, 0], np.where(expected >= cut, 1, -1))
        total += len(got)
        print(tag, len(got), "OK", round(time.perf_counter() - t, 3), flush=True)
    print("total", total)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
