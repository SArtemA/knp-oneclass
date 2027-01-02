"""Метрики детектора: -1 — аномалия, высокий отклик — норма."""

import numpy as np

OBJECTIVES = ("f2", "f_beta", "recall", "balanced_accuracy", "precision", "f1")


def validate_objective(objective, beta, constraints):
    if objective not in OBJECTIVES or type(beta) not in (int, float) or not 0 < beta < 1e150:
        raise ValueError("Проверьте objective и положительный beta")
    if constraints is None:
        return 1.0
    if (
        not isinstance(constraints, dict)
        or set(constraints) != {"fpr"}
        or type(constraints["fpr"]) not in (float, int)
        or not 0 <= constraints["fpr"] <= 1
    ):
        raise ValueError("constraints: требуется fpr от 0 до 1")
    return constraints["fpr"]


def rates(tp, fp, positive, negative, beta):
    def f(b):
        return (
            (1 + b * b) * tp / (b * b * positive + tp + fp)
            if b >= 1
            else (1 + b * b) * tp / np.maximum(b * b * positive + tp + fp, np.finfo(float).tiny)
        )

    return dict(
        recall=tp / positive,
        precision=tp / np.maximum(tp + fp, 1),
        fpr=fp / negative,
        f1=f(1),
        f2=f(2),
        f_beta=f(float(beta)),
        accuracy=(tp + negative - fp) / (positive + negative),
        balanced_accuracy=(tp / positive + 1 - fp / negative) / 2,
    )


def anomaly_metrics(labels, predictions, scores=None, *, beta=2):
    """Обе метки обязательны. При отсутствии тревог precision = 0."""
    validate_objective("f_beta", beta, None)
    y, p = np.asarray(labels), np.asarray(predictions)
    if y.ndim != 1 or set(y) != {-1, 1} or p.shape != y.shape or not np.isin(p, [-1, 1]).all():
        raise ValueError("Ожидаются оба класса ±1 и по одному прогнозу на строку")
    actual = y == -1
    alarm = p == -1
    pos = int(actual.sum())
    neg = len(y) - pos
    tp = int(np.count_nonzero(actual & alarm))
    fp = int(np.count_nonzero(~actual & alarm))
    result = {k: float(v) for k, v in rates(tp, fp, pos, neg, beta).items()}
    result.update(tp=tp, fp=fp, tn=neg - fp, fn=pos - tp)
    if scores is not None:
        x = np.asarray(scores, float)
        if x.shape != y.shape or not np.isfinite(x).all():
            raise ValueError("Нужен конечный отклик на каждую строку")
        order = np.argsort(x)
        end = np.flatnonzero(np.r_[np.diff(x[order]) != 0, True])
        hits = actual[order].cumsum()[end]
        recall = np.r_[0, hits / pos]
        precision = np.r_[1, hits / (end + 1)]
        fpr = np.r_[0, (end + 1 - hits) / neg]
        result.update(
            roc_auc=float(np.diff(fpr) @ (recall[1:] + recall[:-1]) / 2),
            pr_auc=float(np.diff(recall) @ (precision[1:] + precision[:-1]) / 2),
            ap=float(np.diff(recall) @ precision[1:]),
        )
    return result
