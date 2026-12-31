import numpy as np

from .base import Detector
from .oneclass_snn import BACKEND_CPU


def limit_charge(weights, levels):
    # Conservative empirical headroom for excitatory AltAI neurons before reset.
    for i in range(len(levels)):
        while levels[i] + weights[i].sum() > 32767:
            weights[i] = np.rint(weights[i] / 2)
            levels[i] = (levels[i] + 1) // 2


def choose_cut(scores, labels, target_fpr):
    if labels is None:
        # Each cut flags only scores strictly below it.
        candidates, counts = np.unique(scores, return_counts=True)
        fpr = (np.cumsum(counts) - counts) / len(scores)
        cut = int(candidates[fpr <= target_fpr][-1])
        if cut < 1:
            raise ValueError("Целевой FPR недостижим при положительном пороге")
    else:
        pos = np.sort(scores[labels == 1])
        neg = np.sort(scores[labels == -1])
        candidates = np.unique(np.r_[1, scores + 1])
        # Maximize BA exactly; smallest cut wins ties (fewest false alarms).
        gain = np.searchsorted(neg, candidates) * len(pos) - np.searchsorted(pos, candidates) * len(
            neg
        )
        cut = int(candidates[gain.argmax()])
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

    def calibrate(self, x, y=None, *, target_fpr=0.1, backend=BACKEND_CPU):
        """Fit a discrete cut on separate validation data, never on test."""
        a = self._prepare(x)
        if not 0 <= target_fpr < 1:
            raise ValueError("0 <= target_fpr < 1")
        labels = None if y is None else np.asarray(y)
        if labels is not None and (labels.shape != (len(a),) or set(labels) != {-1, 1}):
            raise ValueError("Нужны оба класса +1 и -1")
        scores = self.decision_function(a, backend)
        cut = choose_cut(scores, labels, target_fpr)
        self.threshold_ = cut
        return self
