"""Сравнение с локальными результатами run-34. Передайте каталог bench4 и новый путь вывода."""

import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from knp_oneclass import AutoML, HybridSNN, OneClassSNN, PopulationSNN, load_model


def split_htru(root):
    ref = root / "run-34"
    audit = np.load(root / "audit/HTRU2.npz")
    split = np.load(ref / "HTRU2-split.npz")
    archive = root / "data/372.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == str(audit["archive_sha256"])
    with zipfile.ZipFile(archive) as z, z.open("HTRU_2.csv") as stream:
        data = np.loadtxt(io.TextIOWrapper(stream), delimiter=",")
    x, y = data[:, :-1], np.where(data[:, -1] == 0, 1, -1)
    np.testing.assert_array_equal(y, audit["labels"])
    tr, ca, va, te = [split[k] for k in ("train", "calibration", "validation", "test")]
    np.testing.assert_array_equal(tr, audit["train"])
    np.testing.assert_array_equal(te, audit["test"])
    np.testing.assert_array_equal(np.sort(np.r_[ca, va]), np.sort(audit["validation"]))
    ids = np.r_[tr, ca, va, te]
    assert len(np.unique(audit["group"][ids])) == len(ids) and np.all(y[tr] == 1)
    print("normal/anomaly", [(int(sum(y[i] == 1)), int(sum(y[i] == -1))) for i in (tr, ca, va, te)])
    return x, y, tr, ca, va, te


def main(root, output):
    ref = root / "run-34"
    x, y, tr, ca, va, te = split_htru(root)
    output.mkdir(exist_ok=False)
    np.save(output / "probe.npy", x[te[:37]])
    for tag, m in [
        ("V1", OneClassSNN(6, activation_threshold="auto")),
        ("V2", PopulationSNN()),
        ("V3", HybridSNN()),
        ("AutoML", None),
    ]:
        key = ref / ("HTRU2-0.4.0.dev0-" + tag)
        old = json.loads(Path(str(key) + "-cpu.json").read_text())
        alt = np.load(str(key) + "-altai.npy")
        cpu = np.load(str(key) + "-cpu.npy")
        t = time.perf_counter()
        if m is None:
            opt = AutoML(objective="balanced_accuracy", n_iter=5, n_jobs=2, random_state=42).fit(
                x[tr], x[ca], x[va], y[ca], y[va]
            )
            m = opt.best_estimator_
            print("winner", opt.best_params_)
        else:
            m.fit(x[tr])
            if tag != "V1":
                m.calibrate(x[ca], y[ca], objective="balanced_accuracy")
        elapsed = time.perf_counter() - t
        path = output / (tag + ".npz")
        m.save(path)
        m = load_model(path)
        s = m.decision_function(x[te], backend="numpy")
        np.save(output / (tag + ".npy"), s[:37])
        normal = y[te] == 1
        pred = s >= m.threshold_
        fp = int(sum(normal & ~pred))
        fn = int(sum(~normal & pred))
        ba = 1 - (fp / normal.sum() + fn / (~normal).sum()) / 2
        previous = load_model(str(key) + ".npz")
        replay = previous.decision_function(x[te], backend="numpy")
        print(
            tag,
            dict(
                fit_s=round(elapsed, 4),
                old_s=round(old["fit_s"], 3),
                ratio=round(old["fit_s"] / elapsed, 1),
                cut=float(m.threshold_),
                old_cut=old["cut"],
                ba=float(ba),
                old_ba=old["ba"],
                acc=float(np.mean(pred == normal)),
                fp=fp,
                fn=fn,
                vs_cpu=int(sum(cpu != s)),
                vs_alt=int(sum(alt != s)),
                replay_vs_alt=int(sum(alt != replay)),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
