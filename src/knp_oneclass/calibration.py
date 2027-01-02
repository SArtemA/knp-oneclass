import numpy as np

from .base import Detector
from .metrics import rates, validate_objective
from .oneclass_snn import BACKEND_NUMPY


def limit_charge(weights, levels):
    # Conservative empirical headroom for excitatory AltAI neurons before reset.
    for i in range(len(levels)):
        while levels[i] + weights[i].sum() > 32767:
            weights[i] = np.rint(weights[i] / 2)
            levels[i] = (levels[i] + 1) // 2


def choose_cut(scores, labels, target_fpr, *, objective="f2", beta=2, constraints=None):
    limit = validate_objective(objective, beta, constraints)
    scores = np.asarray(scores, dtype=float)
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(scores % 1)
    ):
        raise ValueError("Ожидаются числа спайков")
    if labels is None and (constraints is not None or objective != "f2"):
        raise ValueError("Без меток используйте target_fpr")
    if labels is None:
        # Each cut flags only scores strictly below it.
        candidates, counts = np.unique(scores, return_counts=True)
        fpr = (np.cumsum(counts) - counts) / len(scores)
        cut = int(candidates[fpr <= target_fpr][-1])
        if cut < 1:
            raise ValueError("Целевой FPR недостижим при положительном пороге")
    else:
        labels = np.asarray(labels)
        if labels.shape != scores.shape or set(labels) != {1, -1}:
            raise ValueError("Нужны оба класса")
        normal = np.sort(scores[labels == 1])
        anomalies = np.sort(scores[labels == -1])
        candidates = np.unique(np.r_[1, scores + 1])
        fp = np.searchsorted(normal, candidates)
        tp = np.searchsorted(anomalies, candidates)
        metrics = rates(tp, fp, len(anomalies), len(normal), beta)
        valid = metrics["fpr"] <= limit
        if not valid.any():
            raise ValueError("Ограничение FPR недостижимо")
        gain = (
            metrics[objective]
            if objective != "balanced_accuracy"
            else tp * len(normal) - fp * len(anomalies)
        )
        cut = int(candidates[valid][gain[valid].argmax()])
    return cut


class CalibratedDetector(Detector):
    missing: str
    center: np.ndarray
    threshold_: int

    def fit(self, x):
        candidate = type(self)(**self.get_params())
        candidate._fit(x)
        self.__dict__ = vars(candidate)
        return self

    def _fit(self, x):
        raise NotImplementedError

    def _prepare(self, x, *, training=False):
        a = np.asarray(x, float)
        if (
            self.missing not in ("raise", "median")
            or a.ndim != 2
            or not len(a)
            or np.isinf(a).any()
        ):
            raise ValueError("Проверьте матрицу и режим missing")
        if not training and (not hasattr(self, "center") or a.shape[1] != len(self.center)):
            raise ValueError("Проверьте размерность модели")
        if not np.isnan(a).any():
            return a
        if self.missing != "median" or (training and np.isnan(a).all(axis=0).any()):
            raise ValueError("Пропуски запрещены или столбец полностью пуст при обучении")
        return np.where(np.isnan(a), np.nanmedian(a, axis=0) if training else self.center, a)

    def calibrate(
        self,
        x,
        y=None,
        *,
        target_fpr=0.1,
        objective="f2",
        beta=2,
        constraints=None,
        backend=BACKEND_NUMPY,
    ):
        """Fit a discrete cut on separate validation data, never on test."""
        a = self._prepare(x)
        if not 0 <= target_fpr < 1:
            raise ValueError("0 <= target_fpr < 1")
        labels = None if y is None else np.asarray(y)
        if labels is not None and (labels.shape != (len(a),) or set(labels) != {-1, 1}):
            raise ValueError("Нужны оба класса +1 и -1")
        scores = self.decision_function(a, backend)
        cut = choose_cut(
            scores, labels, target_fpr, objective=objective, beta=beta, constraints=constraints
        )
        self.threshold_ = cut
        return self
