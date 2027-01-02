"""Ограниченный поиск по архитектурам KNP с раздельной калибровкой."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .calibration import choose_cut
from .hybrid import HybridSNN
from .metrics import anomaly_metrics, validate_objective
from .oneclass_snn import BACKEND_ALTAI, OneClassSNN
from .population import PopulationSNN
from .training import training_backend, validate_device


class BayesianSearch:
    """Discrete Gaussian-process upper confidence bound, updated after each batch."""

    def batches(self, x, seen, budget, jobs, seed):
        kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) ** 2).sum(2))
        remaining = list(range(len(x)))
        rng = np.random.default_rng(seed)
        while remaining and budget:
            if seen:
                ids = [j for j, _ in seen]
                y = np.array([score for _, score in seen])
                cross = kernel[np.ix_(ids, remaining)]
                projection = np.linalg.solve(
                    kernel[np.ix_(ids, ids)] + 1e-6 * np.eye(len(ids)), cross
                )
                mean = y.mean() + (y - y.mean()) @ projection
                std = np.sqrt(np.maximum(0, 1 - (cross * projection).sum(0)))
                priority = mean + 0.25 * std
            else:
                priority = rng.random(len(remaining))
            # Cover each architecture before exploiting posterior scores.
            groups = np.argmax(x[:, :3], axis=1)
            covered = {groups[j] for j, _ in seen}
            order = list(np.argsort(-priority))
            batch = []
            for _ in range(min(jobs, budget, len(order))):
                idx = next((i for i in order if groups[remaining[i]] not in covered), order[0])
                order.remove(idx)
                j = remaining[idx]
                covered.add(groups[j])
                batch.append(j)
            remaining = [j for j in remaining if j not in batch]
            budget -= len(batch)
            yield batch


TYPES = {"prototype": OneClassSNN, "population": PopulationSNN, "hybrid": HybridSNN}


def space(architectures, missing, n):
    for name in architectures:
        if name == "population":
            yield name, dict(missing=missing), [0, 1, 0, 0, 0, 0]
        elif name == "prototype":
            if missing == "median":
                continue
            for steps in (24, 48):
                for k in (3, 6):
                    yield (
                        name,
                        dict(steps=steps, n_prototypes=k, activation_threshold="auto"),
                        [1, 0, 0, steps / 48, k / 6, 0],
                    )
        else:
            for steps in (24, 48):
                for k in sorted({3, 6, min(n, 12)}):
                    for adaptive in (False, True):
                        yield (
                            name,
                            dict(
                                time_steps=steps, n_prototypes=k, adaptive=adaptive, missing=missing
                            ),
                            [0, 0, 1, steps / 48, k / 6, int(adaptive)],
                        )


class AutoML:
    def __init__(
        self,
        *,
        architectures=tuple(TYPES),
        n_iter=8,
        n_jobs=1,
        random_state=42,
        missing="raise",
        target_fpr=0.1,
        objective="f2",
        beta=2,
        constraints=None,
        verify_altai=False,
        device="numpy",
        batch_size=1024,
    ):
        self.architectures = tuple(architectures)
        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.missing = missing
        self.target_fpr = target_fpr
        self.objective, self.beta, self.constraints = objective, beta, constraints
        self.verify_altai = verify_altai
        self.device = device
        self.batch_size = batch_size

    def validate(self):
        validate_objective(self.objective, self.beta, self.constraints)
        validate_device(self.device, self.batch_size)
        if (
            not isinstance(self.verify_altai, bool)
            or type(self.n_iter) is not int
            or type(self.n_jobs) is not int
            or type(self.random_state) is not int
            or self.random_state < 0
            or type(self.target_fpr) not in (int, float)
        ):
            raise ValueError("Проверьте типы параметров AutoML")
        if (
            not self.architectures
            or len(set(self.architectures)) != len(self.architectures)
            or set(self.architectures) - TYPES.keys()
        ):
            raise ValueError("Проверьте архитектуры")
        if (
            self.missing not in ("raise", "median")
            or not 0 <= self.target_fpr < 1
            or not isinstance(self.n_iter, int)
            or self.n_iter < 1
            or self.n_jobs not in (1, 2)
        ):
            raise ValueError("Проверьте параметры поиска")
        return self

    def fit(self, train, calibration, validation, cal_labels=None, val_labels=None):
        self.validate()
        limit = validate_objective(self.objective, self.beta, self.constraints)
        if cal_labels is None and (self.constraints is not None or self.objective != "f2"):
            raise ValueError("Без меток используйте target_fpr")
        a, b, c = [np.asarray(v, float) for v in (train, calibration, validation)]
        if (
            any(
                v.ndim != 2
                or not len(v)
                or np.isinf(v).any()
                or (self.missing == "raise" and np.isnan(v).any())
                for v in (a, b, c)
            )
            or len(a) < 6
            or not 2 <= a.shape[1] <= 512
            or not a.shape[1] == b.shape[1] == c.shape[1]
        ):
            raise ValueError("Нужны три матрицы одинаковой ширины и от 6 обучающих строк")
        if any(
            np.shares_memory(left, right) or np.array_equal(left, right, equal_nan=True)
            for left, right in [(a, b), (a, c), (b, c)]
        ):
            raise ValueError("Разделите обучение, калибровку и валидацию")
        if (cal_labels is None) != (val_labels is None):
            raise ValueError("Нужны оба набора меток или ни одного")
        if cal_labels is not None:
            cal_labels = np.asarray(cal_labels)
            val_labels = np.asarray(val_labels)
            for y, x in [(cal_labels, b), (val_labels, c)]:
                if y.shape != (len(x),) or set(y) != {1, -1}:
                    raise ValueError("Нужны оба класса +1 и -1")
        options = list(space(self.architectures, self.missing, len(a)))
        if not options:
            raise ValueError("V1 не поддерживает импутацию")
        features = np.array([f for _, _, f in options])
        seen: list[tuple[int, float]] = []
        results = []
        successful = []

        engine = training_backend(self.device, self.batch_size)

        def evaluate(j):
            name, params, _ = options[j]
            params = dict(params, device=self.device, batch_size=self.batch_size)
            row = dict(architecture=name, params=params)
            try:
                model = TYPES[name](**params).fit(a)
                scores = model.decision_function(b, engine)
                model.threshold_ = choose_cut(
                    scores,
                    cal_labels,
                    self.target_fpr,
                    objective=self.objective,
                    beta=self.beta,
                    constraints=self.constraints,
                )
                response = model.decision_function(c, engine)
                pred = response >= model.threshold_
                if val_labels is None:
                    score = 1 - abs(float((~pred).mean()) - self.target_fpr)
                else:
                    metrics = anomaly_metrics(
                        val_labels, np.where(pred, 1, -1), response, beta=self.beta
                    )
                    row.update(metrics)
                    if metrics["fpr"] > limit:
                        raise ValueError("Превышен FPR на валидации")
                    score = metrics[self.objective]
                row.update(score=score, cut=int(model.threshold_), steps=int(model.steps))
                return row, model, response
            except ValueError as exc:
                row.update(error=str(exc))
                return row, None, None

        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            for batch in BayesianSearch().batches(
                features, seen, self.n_iter, self.n_jobs, self.random_state
            ):
                for j, (row, model, response) in zip(
                    batch, executor.map(evaluate, batch), strict=True
                ):
                    results.append(row)
                    seen.append((j, row.get("score", 0.0)))
                    if model is not None:
                        successful.append((row, model, response))
        for key in ("best_params_", "best_estimator_", "best_score_"):
            vars(self).pop(key, None)
        self.results_ = results
        for row, model, response in sorted(
            successful, key=lambda t: (-t[0]["score"], t[0]["steps"])
        ):
            if self.verify_altai:
                alt = model.decision_function(c, BACKEND_ALTAI)
                row["mismatches"] = int(np.count_nonzero(response != alt))
                if row["mismatches"]:
                    continue
            self.best_score_ = row["score"]
            self.best_params_ = dict(architecture=row["architecture"], **row["params"])
            self.best_estimator_ = model
            return self
        raise ValueError("Нет пригодных моделей: проверьте результаты поиска и совпадение бэкендов")
