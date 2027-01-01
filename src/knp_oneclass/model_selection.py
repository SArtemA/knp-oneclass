"""Подбор конфигурации без передачи аномалий в fit."""

from itertools import product
from math import prod
from random import Random
from typing import Any

import numpy as np

from .hybrid import HybridSNN
from .metrics import OBJECTIVES, anomaly_metrics
from .oneclass_snn import BACKEND_NUMPY, OneClassSNN
from .population import PopulationSNN


class GridSearch:
    def __init__(
        self,
        estimator,
        param_grid,
        *,
        cv=5,
        scoring="f2",
        random_state=42,
        target_fpr=0.1,
        validation_backend=BACKEND_NUMPY,
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.target_fpr = target_fpr
        self.validation_backend = validation_backend

    def _candidates(self, axes):
        return product(*axes)

    def _splits(self, y):
        normal = np.flatnonzero(y == 1)
        abnormal = np.flatnonzero(y == -1)
        if not isinstance(self.cv, int) or not 2 <= self.cv <= len(normal):
            raise ValueError("Недостаточно нормальных строк для cv >= 2")
        if self.scoring in OBJECTIVES:
            if len(abnormal) < self.cv:
                raise ValueError("Для оценки нужна хотя бы одна аномалия на фолд")
        elif self.scoring != "normal_calibration" or len(abnormal) or not 0 <= self.target_fpr < 1:
            raise ValueError("normal_calibration требует только норму и 0 <= target_fpr < 1")
        rng = np.random.default_rng(self.random_state)
        positives = np.array_split(rng.permutation(normal), self.cv)
        negatives = np.array_split(rng.permutation(abnormal), self.cv)
        for pos, neg in zip(positives, negatives, strict=True):
            yield np.setdiff1d(normal, pos), np.r_[pos, neg]

    def fit(self, x, y=None):
        x = np.asarray(x, float)
        if (
            x.ndim != 2
            or np.isinf(x).any()
            or (np.isnan(x).any() and getattr(self.estimator, "missing", None) != "median")
        ):
            raise ValueError("Нужна конечная матрица X")
        labels = np.ones(len(x), int) if y is None else np.asarray(y)
        if labels.shape != (len(x),) or not np.isin(labels, [-1, 1]).all():
            raise ValueError("Ожидается одна метка +1 или -1 на строку")
        splits = list(self._splits(labels))
        base = self.estimator.get_params()
        axes = [tuple(values) for values in self.param_grid.values()]
        if self.param_grid.keys() - base.keys() or not all(axes):
            raise ValueError("Неизвестный параметр или пустая ось поиска")
        results: list[dict[str, Any]] = []
        for point in self._candidates(axes):
            params = dict(zip(self.param_grid, point, strict=True))
            scores = []
            for train, valid in splits:
                model = type(self.estimator)(**(base | params)).fit(x[train])
                if isinstance(model, (OneClassSNN, PopulationSNN, HybridSNN)):
                    pred = model.predict(x[valid], backend=self.validation_backend)
                else:
                    pred = model.predict(x[valid])
                normal = labels[valid] == 1
                fpr = float(np.mean(pred[normal] == -1))
                if self.scoring in OBJECTIVES:
                    score = anomaly_metrics(labels[valid], pred)[self.scoring]
                else:
                    score = 1 - abs(fpr - self.target_fpr)
                scores.append(score)
            results.append(dict(params=params, score=float(np.mean(scores)), fold_scores=scores))
        best = max(results, key=lambda row: row["score"])
        self.best_estimator_ = type(self.estimator)(**(base | best["params"])).fit(x[labels == 1])
        self.cv_results_ = results
        self.best_params_ = best["params"]
        self.best_score_ = best["score"]
        return self


class RandomSearch(GridSearch):
    def __init__(self, estimator, param_grid, *, n_iter=10, **kwargs):
        super().__init__(estimator, param_grid, **kwargs)
        self.n_iter = n_iter

    def _candidates(self, axes):
        if not isinstance(self.n_iter, int) or self.n_iter < 1:
            raise ValueError("n_iter должен быть положительным целым")
        total = prod(map(len, axes))
        for idx in Random(self.random_state).sample(range(total), min(total, self.n_iter)):
            point = []
            for axis in reversed(axes):
                idx, i = divmod(idx, len(axis))
                point.append(axis[i])
            yield tuple(reversed(point))
