"""Normal-only calibration. Every score is emitted by the KNP runner."""

import numpy as np

from .calibration import CalibratedDetector, limit_charge
from .encoders import RateEncoder
from .oneclass_snn import BACKEND_ALTAI, _run_backend
from .training import TorchTraining


class PopulationSNN(CalibratedDetector):
    def __init__(self, *, missing="raise", device="numpy", batch_size=1024):
        self.device = device
        self.batch_size = batch_size
        self.missing = missing

    def _encode(self, x):
        a = self._prepare(x)
        return RateEncoder(self.center, self.scale).transform(a)

    def _fit(self, x):
        engine = self._training()
        x = self._prepare(x, training=True)
        if x.ndim != 2 or len(x) < 6 or not 2 <= x.shape[1] <= 512 or not np.isfinite(x).all():
            raise ValueError("Expected >=6 finite normal examples, 2..512 features")
        self.center = np.median(x, axis=0)
        mad = 1.4826 * np.median(abs(x - self.center), axis=0)
        self.scale = np.maximum.reduce([mad, x.std(0), 1e-8 * (1 + abs(self.center))])
        rates = self._encode(x)
        # Small calibration sets cannot estimate tail quantiles reliably.
        n, d = x.shape
        k = min(16, max(6, int(np.ceil(np.sqrt(n) / 1.5))), d)
        rng = np.random.default_rng(42)
        # Every feature connects to half the neurons; independent of test labels.
        self.weights = np.zeros((k, d), dtype=int)
        for j, col in enumerate(rng.permutation(d)):
            ids = (j + np.arange(k // 2)) % k
            self.weights[ids, col] = rng.integers(48, 129, size=len(ids))
        self.steps = next(
            t
            for t in (24, 32, 48, 64)
            if t == 64 or np.mean(abs(np.rint(rates * t) / t - rates)) <= 0.008
        )
        charge = (
            engine.charge(rates, self.steps, self.weights)
            if isinstance(engine, TorchTraining)
            else np.floor(rates * self.steps + 0.5) @ self.weights.T
        )
        # Stagger firing levels so a small feature shift need not silence the whole population.
        self.levels = np.clip(
            np.rint(np.median(charge, axis=0) / np.linspace(3.3, 7.7, k)), 1, 65535
        ).astype(int)
        limit_charge(self.weights, self.levels)
        scores = self.decision_function(x, engine)
        lower = float(np.quantile(scores, 0.05, method="lower"))
        margin = 2.5 * np.std(scores) / np.sqrt(n) + (0.2 * lower if n < 20 else 0.0)
        self.cut = max(1, int(np.floor(lower - margin)))
        if not scores.any():
            raise ValueError("No spikes during calibration")

    def decision_function(self, x, backend=BACKEND_ALTAI):
        if not hasattr(self, "weights"):
            raise ValueError("Сначала вызовите fit или загрузите модель")
        return _run_backend(
            self._resolve(backend), self.weights, self._encode(x), self.steps, self.levels
        )

    def predict(self, x, backend=BACKEND_ALTAI):
        return np.where(self.decision_function(x, backend) >= self.cut, 1, -1)

    @property
    def threshold_(self):
        return self.cut

    @threshold_.setter
    def threshold_(self, value):
        self.cut = value

    def save(self, path):
        np.savez(
            path,
            kind="population",
            missing=self.missing,
            weights=self.weights,
            levels=self.levels,
            center=self.center,
            scale=self.scale,
            steps=self.steps,
            cut=self.cut,
        )

    @classmethod
    def load(cls, path):
        m = cls()
        with np.load(path, allow_pickle=False) as d:
            m.missing = str(d.get("missing", "raise"))
            m.weights = d["weights"]
            m.levels = d["levels"]
            m.scale = d["scale"]
            m.center = d["center"]
            m.steps = int(d["steps"])
            m.cut = int(d["cut"])
        if (
            m.weights.shape != (m.levels.size, m.center.size)
            or m.center.shape != m.scale.shape
            or (m.scale <= 0).any()
            or not np.isfinite(m.scale).all()
            or m.cut < 1
        ):
            raise ValueError("Повреждённая модель PopulationSNN")
        return m
