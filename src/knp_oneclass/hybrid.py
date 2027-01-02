"""V3: две группы скрытых нейронов и банк выходных нейронов KNP."""

import json

import numpy as np

from .calibration import CalibratedDetector, limit_charge
from .encoders import RateEncoder
from .oneclass_snn import BACKEND_ALTAI, BACKEND_CPU, _run_backend
from .training import TorchTraining


class HybridSNN(CalibratedDetector):
    """Экспериментальная сеть. Модель обучается только на нормальных строках."""

    def __init__(
        self,
        *,
        n_prototypes=None,
        time_steps=48,
        contamination=0.1,
        random_state=42,
        backend="altai",
        optimization="accuracy",
        adaptive=False,
        missing="raise",
        device="numpy",
        batch_size=1024,
    ):
        self.device = device
        self.batch_size = batch_size
        self.n_prototypes = n_prototypes
        self.time_steps = time_steps
        self.contamination = contamination
        self.random_state = random_state
        self.backend = backend
        self.optimization = optimization

        self.adaptive = adaptive
        self.missing = missing

    def _learn_width(self, x):
        deviation = abs((x - self.center) / self.scale)
        return np.maximum(1.0, np.quantile(deviation, 0.95, axis=0))

    def _encode(self, x):
        a = self._prepare(x)
        return RateEncoder(self.center, self.scale, width=self.width_).transform(a)

    def _fit(self, x):
        engine = self._training()
        a = self._prepare(x, training=True)
        if a.ndim != 2 or len(a) < 6 or not 2 <= a.shape[1] <= 512 or not np.isfinite(a).all():
            raise ValueError("Нужно от 6 нормальных строк и 2–512 признаков")
        n, d = a.shape
        self.center = np.median(a, axis=0)
        self.scale = np.maximum.reduce(
            [
                a.std(0),
                1.4826 * np.median(abs(a - self.center), axis=0),
                1e-8 * (1 + abs(self.center)),
            ]
        )
        self.width_ = self._learn_width(a) if self.adaptive else np.full(d, 2.5)
        rates = self._encode(a)
        direction = rates[:, : 2 * d]
        rng = np.random.default_rng(self.random_state)
        k = self.n_prototypes
        if k is None:
            k = min(6, max(3, int(np.sqrt(n))))
        if (
            not isinstance(k, int)
            or not 1 <= k <= min(n, 94)
            or self.backend not in ("cpu", "altai")
            or not 0 <= self.contamination < 1
            or self.optimization not in ("balanced", "accuracy", "performance")
            or not isinstance(self.time_steps, int)
            or not 1 <= self.time_steps <= 65535
        ):
            raise ValueError("Проверьте параметры HybridSNN")
        centers = direction[rng.choice(n, k, replace=False)].copy()
        if isinstance(engine, TorchTraining):
            centers = engine.centers(direction, centers, directional=True)
        else:
            for _ in range(20):
                labels = (direction @ centers.T).argmax(1)
                for j in range(k):
                    subset = direction[labels == j]
                    if len(subset):
                        center = subset.mean(0)
                        centers[j] = center / np.linalg.norm(center)
        self.steps = self.time_steps
        if self.optimization != "accuracy":
            # Choose the shortest horizon meeting the requested rate error budget.
            tolerance = 0.008 if self.optimization == "balanced" else 0.016
            for t in (16, 24, 32, 48, 64):
                if t >= self.time_steps:
                    break
                if np.mean(abs(np.floor(rates * t + 0.5) / t - rates)) <= tolerance:
                    self.steps = t
                    break
        self.weights = np.zeros((2 * k, 3 * d), dtype=int)
        self.weights[:k, : 2 * d] = np.rint(centers * 255).astype(int)
        for j, index in enumerate(rng.permutation(d)):
            selected = (j + np.arange((k + 1) // 2)) % k
            self.weights[k + selected, 2 * d + index] = rng.integers(48, 129, size=len(selected))
        charge = (
            engine.charge(rates, self.steps, self.weights)
            if isinstance(engine, TorchTraining)
            else np.floor(rates * self.steps + 0.5) @ self.weights.T
        )
        # First bank tests similarity, second measures local departures from normal.
        proto = np.quantile(charge[:, :k], np.linspace(0.05, 0.65, k), axis=0).diagonal()
        radial = np.median(charge[:, k:], axis=0) / np.linspace(2.5, 5.5, k)
        self.levels = np.maximum(1, np.rint(np.r_[proto, radial]).astype(int))
        limit_charge(self.weights, self.levels)
        scores = self.decision_function(a, engine)
        if not scores.any():
            raise ValueError("Нет отклика при калибровке")
        low = np.quantile(scores, self.contamination, method="lower")
        self.threshold_ = max(1, int(np.floor(low * (0.8 if n < 20 else 1))))

    def decision_function(self, x, backend=None):
        if backend is None:
            backend = BACKEND_CPU if self.backend == "cpu" else BACKEND_ALTAI
        if not hasattr(self, "weights"):
            raise ValueError("Сначала вызовите fit")
        return _run_backend(
            self._resolve(backend),
            self.weights,
            self._encode(x),
            self.steps,
            self.levels,
            fusion=True,
        )

    def predict(self, x, backend=None):
        return np.where(self.decision_function(x, backend) >= self.threshold_, 1, -1)

    def save(self, path):
        np.savez(
            path,
            kind="hybrid",
            config=json.dumps(self.get_params()),
            center=self.center,
            width=self.width_,
            scale=self.scale,
            weights=self.weights,
            levels=self.levels,
            steps=self.steps,
            cut=self.threshold_,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = (
                cls(**json.loads(str(z["config"])))
                if "config" in z
                else cls(time_steps=int(z["steps"]))
            )
            model.center = z["center"]
            model.scale = z["scale"]
            model.width_ = z.get("width", np.full_like(model.scale, 2.5, dtype=float))
            model.weights = z["weights"]
            model.levels = z["levels"]
            model.steps = int(z["steps"])
            model.threshold_ = int(z["cut"])
        if (
            model.weights.shape != (model.levels.size, 3 * model.center.size)
            or model.width_.shape != model.center.shape
            or not np.isfinite(model.width_).all()
            or np.any(model.width_ <= 0)
            or model.scale.shape != model.center.shape
            or not np.isfinite(model.scale).all()
            or np.any(model.scale <= 0)
            or model.threshold_ < 1
        ):
            raise ValueError("Повреждённая модель HybridSNN")
        return model
