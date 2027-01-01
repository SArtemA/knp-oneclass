"""Сверка NumPy и PyTorch на одном разбиении HTRU2, без запуска KNP."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from offline_htru2 import split_htru

from knp_oneclass import AutoML, create_model, load_model


def main(root, output, device):
    x, y, tr, ca, va, te = split_htru(root)
    output.mkdir(exist_ok=False)
    print(torch.__version__, torch.cuda.is_available(), torch.get_num_threads())
    total = 0
    for tag, kind in [
        ("V1", "prototype"),
        ("V2", "population"),
        ("V3", "hybrid"),
        ("AutoML", None),
    ]:
        results = []
        for dev in ("numpy", device):
            backend = "numpy" if dev == "numpy" else "torch"
            start = time.perf_counter()
            if kind:
                kw = {"n_prototypes": 6} if tag == "V1" else {}
                model = create_model(kind, device=dev, **kw).fit(x[tr])
                if tag != "V1":
                    model.calibrate(x[ca], y[ca], objective="balanced_accuracy", backend=backend)
            else:
                opt = AutoML(
                    objective="balanced_accuracy", device=dev, n_iter=5, n_jobs=1, random_state=42
                ).fit(x[tr], x[ca], x[va], y[ca], y[va])
                model = opt.best_estimator_
            elapsed = time.perf_counter() - start
            scores = model.decision_function(x[te], backend=backend)
            results.append((elapsed, scores, model.threshold_))
        path = output / (tag + ".knpmodel")
        model.export(path)
        restored = load_model(path)
        assert restored.threshold_ == results[1][2] == results[0][2]
        np.testing.assert_array_equal(results[0][1], scores)
        np.testing.assert_array_equal(restored.decision_function(x[te], backend="numpy"), scores)
        pred = scores >= restored.threshold_
        normal = y[te] == 1
        fp = sum(normal & ~pred)
        fn = sum(~normal & pred)
        print(
            tag,
            model.device_,
            "numpy,torch seconds",
            *(round(row[0], 4) for row in results),
            "fp fn",
            fp,
            fn,
            "BA",
            round(1 - (fp / normal.sum() + fn / (~normal).sum()) / 2, 6),
            "diff",
            int(sum(scores != results[0][1])),
            flush=True,
        )
        total += len(scores)
    print("checked", total)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
