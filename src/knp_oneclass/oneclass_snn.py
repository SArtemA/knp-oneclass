#!/usr/bin/env python3
"""
OneClassSNN — одноклассовый детектор аномалий на импульсной нейросети
для эмулятора нейроморфного процессора AltAI-2 (Kaspersky Neuromorphic Platform).

Нейроморфный аналог One-Class SVM с RBF-ядром:
  - fit()      — прототипы нормального класса (k-means) квантуются в веса ±255,
                 порог калибруется по квантилю contamination на обучающих данных;
  - predict()  — образец кодируется частотой спайков и исполняется на бэкенде
                 (CPU для отладки, libknp-altai-backend.so — эмулятор AltAI-2),
                 низкий спайковый отклик = аномалия.

Архитектура сети (см. ARCH):
  input (N признаков, rate-coding) -- DeltaSynapse --> hidden (K нейронов AltAILIF)

Нужен исполнитель oneclass_runner в PATH или KNP_RUNNER (см. README.md).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .base import Detector
from .simulation import simulate, spike_counts
from .training import TorchTraining

# --- Архитектура сети -------------------------------------------------------

ARCH = {
    "input": {"encoding": "rate", "description": "N признаков -> спайки с частотой v*steps"},
    "hidden": {
        "neuron": "AltAILIF",
        "params": {
            "potential_leak_": 0,
            "is_reset_": True,
            "potential_reset_value_": 0,
            "negative_activation_threshold_": 0,
            # activation_threshold_ задаётся параметром activation_threshold
        },
    },
    "synapse": "DeltaSynapse (delay=1, EXCITATORY/INHIBITORY по знаку веса)",
    "quantization": "веса — целые в диапазоне [-255, 255] (ограничение AltAI-2)",
}

BACKEND_NUMPY = "numpy"
BACKEND_CPU = "/usr/lib/libknp-cpu-single-threaded-backend.so"
BACKEND_ALTAI = "/usr/lib/libknp-altai-backend.so"

_HERE = os.path.dirname(os.path.abspath(__file__))


def _runner(reference=False):
    name = "reference" if reference else "oneclass_runner"
    configured = os.getenv("KNP_RUNNER")
    candidate = (
        (os.path.join(os.path.dirname(configured), name) if reference else configured)
        if configured
        else shutil.which(name)
    )
    if not candidate or not os.path.isfile(candidate) or not os.access(candidate, os.X_OK):
        raise FileNotFoundError("Нужен исполнитель KNP: укажите KNP_RUNNER или используйте Docker")
    return candidate


# --- Низкоуровневый вызов раннера -------------------------------------------


def _reference(backend_path, weights_int, samples, steps, activation_threshold, workdir=None):
    """Прогнать samples через SNN на указанном бэкенде, вернуть спайковые скоры."""
    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="oneclass_") as directory:
            return _reference(
                backend_path, weights_int, samples, steps, activation_threshold, directory
            )
    if (
        samples.ndim != 2
        or not samples.size
        or weights_int.ndim != 2
        or not weights_int.size
        or samples.shape[1] != weights_int.shape[1]
        or not np.isfinite(samples).all()
        or np.any((samples < 0) | (samples > 1))
        or not np.isfinite(weights_int).all()
        or np.any(np.abs(weights_int) > 255)
    ):
        raise ValueError("Invalid runner inputs or incompatible feature counts")
    proto_csv = os.path.join(workdir, "prototypes.csv")
    data_csv = os.path.join(workdir, "samples.csv")
    np.savetxt(proto_csv, weights_int, fmt="%d", delimiter=",")
    np.savetxt(data_csv, samples, fmt="%.6f", delimiter=",")
    out = subprocess.run(
        [_runner(True), backend_path, proto_csv, data_csv, str(steps), str(activation_threshold)],
        capture_output=True,
        text=True,
        check=True,
    )
    # stdout раннера содержит и логи KNP — берём только числовые строки (скоры).
    scores = []
    for line in out.stdout.splitlines():
        line = line.strip()
        try:
            scores.append(float(line))
        except ValueError:
            continue
    if len(scores) != len(samples) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid runner output: {len(scores)} scores for {len(samples)} samples")
    return np.array(scores, dtype=float)


def _run_backend(backend_path, weights_int, samples, steps, activation_threshold, *, fusion=False):
    if isinstance(backend_path, TorchTraining):
        return simulate(
            weights_int, samples, steps, activation_threshold, fusion=fusion, trainer=backend_path
        ).astype(float)
    if backend_path == BACKEND_NUMPY:
        return simulate(weights_int, samples, steps, activation_threshold, fusion=fusion).astype(
            float
        )
    if (
        samples.ndim != 2
        or not samples.size
        or weights_int.ndim != 2
        or not weights_int.size
        or samples.shape[1] != weights_int.shape[1]
        or not np.isfinite(samples).all()
        or np.any((samples < 0) | (samples > 1))
        or not np.isfinite(weights_int).all()
        or np.any(np.abs(weights_int) > 255)
        or not np.issubdtype(weights_int.dtype, np.integer)
    ):
        raise ValueError("Invalid runner inputs or incompatible feature counts")
    levels = np.asarray(activation_threshold)
    if (
        levels.shape not in ((), (len(weights_int),))
        or not np.issubdtype(levels.dtype, np.integer)
        or np.any(levels < 1)
        or np.any(levels > 65535)
    ):
        raise ValueError("Expected an integer or one threshold per neuron")
    if fusion and levels.ndim != 1:
        raise ValueError("Fusion requires a vector of thresholds")
    extra = levels.astype("<u2").tobytes() if levels.ndim else b""
    if os.getenv("KNP_REFERENCE") == "1":
        if extra:
            raise ValueError("Legacy reference requires scalar activation")
        return _reference(backend_path, weights_int, samples, steps, activation_threshold)
    # Conservative envelope measured on KNP 2.0.0, not a hardware specification.
    # At 64 x 64 inputs we observed silent loss of AltAI spikes.
    if not 1 <= steps <= 65535:
        raise ValueError("Invalid steps")
    batch = min(
        len(samples),
        int(os.getenv("KNP_BATCH", "32")),
        32,
        2048 // samples.shape[1],
        32_000_000 // (samples.shape[1] * int(steps)),
        192 // (len(weights_int) + (3 if fusion else 0)),
    )
    if batch < 1:
        raise ValueError("Invalid batch size or sample exceeds runner limits")
    # Quantize once, preserving legacy six-place CSV rounding before rate coding.
    counts = spike_counts(samples, steps)

    def execute(packet, size):
        header = np.asarray(
            [
                *packet.shape,
                len(weights_int),
                steps,
                65536 if fusion else (0 if extra else int(levels)),
                size,
            ],
            dtype="<u4",
        )
        payload = header.tobytes() + extra + weights_int.astype("<i2").tobytes() + packet.tobytes()
        result = subprocess.run([_runner(), backend_path], input=payload, capture_output=True)
        if result.returncode:
            raise RuntimeError(
                f"KNP [{result.returncode}] {(result.stdout + result.stderr)[-800:]!r}"
            )
        scores = np.array(
            [int(s[10:]) for s in result.stdout.splitlines() if s.startswith(b"KNP_SCORE ")], float
        )
        if len(scores) != len(packet):
            raise RuntimeError("KNP score count mismatch")
        return scores

    # Probe an active row at every position before using batched AltAI inference.
    # Never return simulated scores as a substitute for the device response.
    if backend_path == BACKEND_ALTAI and batch > 1 and np.all(weights_int >= 0):
        reference = simulate(
            weights_int, samples[:batch], steps, activation_threshold, fusion=fusion
        )
        active = int(reference.argmax())
        if not reference[active]:
            batch = 1
        else:
            while batch:
                tail = len(samples) % batch
                probe = np.repeat(counts[active : active + 1], batch + tail, axis=0)
                if np.all(execute(probe, batch) == reference[active]):
                    break
                batch -= 1
            if not batch:
                raise RuntimeError("AltAI-2: несовпадение даже при пакете 1")
    return execute(counts, batch)


# --- Модель ------------------------------------------------------------------


class OneClassSNN(Detector):
    """Одноклассовый классификатор на SNN. API в стиле sklearn."""

    def __init__(
        self,
        n_prototypes=8,
        steps=30,
        activation_threshold=4000,
        contamination=0.1,
        random_state=42,
        *,
        device="numpy",
        batch_size=1024,
    ):
        self.device = device
        self.batch_size = batch_size
        self.n_prototypes = n_prototypes
        self.steps = steps
        self.activation_threshold = activation_threshold
        self.auto = activation_threshold == "auto"
        self.contamination = contamination
        self.random_state = random_state
        self.architecture = ARCH

    def get_params(self, deep=True):
        params = super().get_params(deep)
        if self.auto:
            params["activation_threshold"] = "auto"
        return params

    def _to_unit(self, X):
        """Сдвиг в неотрицательную область + L2-нормализация каждого образца.

        После этого потенциал нейрона-прототипа пропорционален косинусной
        близости образца к прототипу — нейрон срабатывает только на «похожих».
        """
        X = np.asarray(X, dtype=float) - self.x_offset_
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("Expected a finite nonempty 2D matrix")
        X = np.clip(X, 0.0, None)
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return X / norm

    # -- обучение (только нормальный класс) --
    def fit(self, X, backend=None):
        engine = self._training()
        if backend is None:
            backend = engine
        X = np.asarray(X, dtype=float)
        if (
            X.ndim != 2
            or not X.size
            or not np.isfinite(X).all()
            or not 1 <= self.n_prototypes <= len(X)
            or not 0 <= self.contamination <= 1
            or not 1 <= self.steps <= 65535
            or (not self.auto and not 1 <= self.activation_threshold <= 65535)
        ):
            raise ValueError("Invalid training matrix or model parameters")
        self.x_offset_ = X.min()
        Xn = self._to_unit(X)

        # Прототипы: k-means (на единичной сфере).
        rng = np.random.default_rng(self.random_state)
        centers = Xn[rng.choice(len(Xn), self.n_prototypes, replace=False)]
        if isinstance(engine, TorchTraining):
            centers = engine.centers(Xn, centers, directional=False)
        else:
            previous = None
            for _ in range(25):
                d = ((Xn[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
                labels = d.argmin(axis=1)
                if previous is not None and np.array_equal(labels, previous):
                    break
                previous = labels
                for k in range(self.n_prototypes):
                    if (labels == k).any():
                        centers[k] = Xn[labels == k].mean(axis=0)
        norms = np.linalg.norm(centers, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero-length prototype: check training data")
        centers /= norms
        self.prototypes_ = centers

        # Квантование в целые веса AltAI-2.
        self.weights_int_ = np.clip(np.round(centers * 255), -255, 255).astype(int)

        # Калибровка порога по обучающей выборке.
        if self.auto:
            # Seek highest activation with a positive lower quantile on normal data only.
            # Nonnegative LIF weights: first firing is monotonic in the activation.
            low, high, best = 1, min(65535, 255 * self.steps * 2), None
            while low <= high:
                self.activation_threshold = (low + high) // 2
                scores = self._scores(Xn, backend)
                if np.quantile(scores, self.contamination) > 0:
                    best = self.activation_threshold
                    low = best + 1
                else:
                    high = self.activation_threshold - 1
            if best is None:
                raise ValueError("No positive calibration possible")
            self.activation_threshold = best
        train_scores = self._scores(Xn, backend)
        self.threshold_ = float(np.quantile(train_scores, self.contamination))
        return self

    # -- скор (чем выше, тем "нормальнее") --
    def decision_function(self, X, backend=BACKEND_ALTAI):
        if not hasattr(self, "threshold_"):
            raise ValueError("Сначала вызовите fit или загрузите модель")
        return self._scores(self._to_unit(X), self._resolve(backend))

    def predict(self, X, backend=BACKEND_ALTAI):
        """+1 = норма, -1 = аномалия (как в sklearn OneClassSVM)."""
        return np.where(self.decision_function(X, backend) >= self.threshold_, 1, -1)

    def _scores(self, Xn, backend):
        return _run_backend(backend, self.weights_int_, Xn, self.steps, self.activation_threshold)

    # -- сохранение/загрузка --
    def save(self, path):
        np.savez(
            path,
            kind="prototype",
            x_offset=self.x_offset_,
            weights=self.weights_int_,
            threshold=self.threshold_,
            steps=self.steps,
            act=self.activation_threshold,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            d = {key: archive[key] for key in ("steps", "act", "weights", "threshold", "x_offset")}
        m = cls(
            n_prototypes=len(d["weights"]),
            steps=int(d["steps"]),
            activation_threshold=int(d["act"]),
        )
        m.x_offset_ = float(d["x_offset"])
        m.weights_int_, m.threshold_ = d["weights"], float(d["threshold"])
        return m


# --- Демо ---------------------------------------------------------------------


def _roc_auc(scores_pos, scores_neg):
    """AUC вручную: P(score_normal > score_anomaly)."""
    return float(
        (scores_pos[:, None] > scores_neg[None, :]).mean()
        + 0.5 * (scores_pos[:, None] == scores_neg[None, :]).mean()
    )


def demo():
    rng = np.random.default_rng(0)
    # Нормальный класс — компактное облако в 5-мерном пространстве.
    # Аномалии — разреженные всплески: одна случайная координата зашкаливает.
    mu = np.array([0.35, 0.30, 0.40, 0.25, 0.45])
    X_train = rng.normal(mu, 0.05, size=(300, 5))
    X_test_normal = rng.normal(mu, 0.05, size=(60, 5))
    X_test_anomaly = np.full((60, 5), 0.05) + np.eye(5)[rng.integers(0, 5, 60)] * 0.9

    print("Архитектура SNN:", json.dumps(ARCH, ensure_ascii=False, indent=2))
    model = OneClassSNN(n_prototypes=6, steps=30, activation_threshold=4000, contamination=0.1)
    print("\n[fit] обучение на нормальном классе (калибровка на CPU-бэкенде)...")
    model.fit(X_train)
    print(f"[fit] порог спайкового скора: {model.threshold_:.1f}")

    print("\n[predict] инференс на эмуляторе AltAI-2...")
    test = np.vstack([X_test_normal, X_test_anomaly])
    s_altai = model.decision_function(test)
    s_normal, s_anomaly = np.split(s_altai, [len(X_test_normal)])
    auc = _roc_auc(s_normal, s_anomaly)
    pred = np.where(s_altai >= model.threshold_, 1, -1)
    y_true = np.concatenate([np.ones(len(X_test_normal)), -np.ones(len(X_test_anomaly))])
    acc = float((pred == y_true).mean())
    print(f"Эмулятор AltAI-2:  ROC AUC = {auc:.3f},  accuracy = {acc:.3f}")

    # Контроль: эмулятор vs CPU-бэкенд (результаты должны совпадать).
    s_cpu = model.decision_function(test, backend=BACKEND_CPU)
    print(
        f"Совпадение скоров CPU/AltAI: {np.array_equal(s_cpu, s_altai)} "
        f"(max diff = {np.abs(s_cpu - s_altai).max():.0f})"
    )

    # Опциональный бейзлайн sklearn.
    try:
        from sklearn.metrics import roc_auc_score
        from sklearn.svm import OneClassSVM

        svm = OneClassSVM(nu=0.1, kernel="rbf", gamma="scale").fit(X_train)
        auc_sk = roc_auc_score(
            [1] * len(X_test_normal) + [0] * len(X_test_anomaly),
            np.concatenate(
                [svm.decision_function(X_test_normal), svm.decision_function(X_test_anomaly)]
            ),
        )
        print(f"sklearn OneClassSVM (бейзлайн): ROC AUC = {auc_sk:.3f}")
    except ImportError:
        print("sklearn не установлен — бейзлайн пропущен (pip install scikit-learn)")

    model.save("oneclass_model.npz")
    print(f"\nМодель сохранена: {'oneclass_model.npz'}")


if __name__ == "__main__":
    sys.exit(demo())
