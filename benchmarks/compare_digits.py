import numpy as np


def split(y):
    zeros = np.random.default_rng(42).permutation(np.flatnonzero(y == 0))
    train = zeros[: len(zeros) * 7 // 10]
    return train, np.setdiff1d(np.arange(len(y)), train)


def errors(labels, prediction):
    return (
        np.count_nonzero((labels == 0) & (prediction == -1)),
        np.count_nonzero((labels != 0) & (prediction == 1)),
    )


def tuned_split(y):
    from sklearn.model_selection import train_test_split

    train, rest = split(y)
    val, test = train_test_split(rest, train_size=0.33, stratify=y[rest], random_state=123)
    return train, val, test


def make_model(tuned):
    from knp_oneclass.oneclass_snn import OneClassSNN

    return OneClassSNN(
        n_prototypes=6, contamination=0.1, activation_threshold=7000 if tuned else 4000
    )


def main():
    import os

    from sklearn.datasets import load_digits
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.svm import OneClassSVM

    from knp_oneclass.oneclass_snn import BACKEND_CPU

    x, y = load_digits(return_X_y=True)
    auto = os.getenv("DIGITS_MODE") == "auto"
    tuned = auto or os.getenv("DIGITS_MODE") == "tuned"
    if tuned:
        train, _, test = tuned_split(y)
    else:
        train, test = split(y)
    labels = y[test]
    normal = labels == 0
    print(
        f"Digits: train={len(train)} zeros, test={len(test)}: "
        f"{normal.sum()} zeros, {(~normal).sum()} anomalies"
    )
    from knp_oneclass.oneclass_snn import OneClassSNN

    snn = (OneClassSNN(6, activation_threshold="auto") if auto else make_model(tuned)).fit(x[train])
    print("Neuron activation threshold:", snn.activation_threshold)
    rows = []
    if tuned:
        baseline = make_model(False).fit(x[train])
        old = baseline.decision_function(x[test], BACKEND_CPU)
        rows.append(("Original SNN CPU", old, np.where(old >= baseline.threshold_, 1, -1)))
    svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(x[train])
    scores = snn.decision_function(x[test])
    cpu = snn.decision_function(x[test], backend=BACKEND_CPU)
    print(
        f"CPU/AltAI mismatches={np.count_nonzero(cpu != scores)}, "
        f"max diff={np.max(np.abs(cpu - scores))}, threshold={snn.threshold_}"
    )
    for name, values, pred in rows + [
        ("AltAI-2 SNN", scores, np.where(scores >= snn.threshold_, 1, -1)),
        ("One-Class SVM", svm.decision_function(x[test]), svm.predict(x[test])),
    ]:
        alarms, misses = errors(labels, pred)
        print(
            f"{name}: ROC AUC={roc_auc_score(normal, values):.6f}, "
            f"balanced accuracy={balanced_accuracy_score(normal, pred == 1):.6f}, "
            f"accuracy={np.mean(normal == (pred == 1)):.6f}, "
            f"false alarms={alarms}, missed anomalies={misses}"
        )
    np.testing.assert_array_equal(cpu, scores)


if __name__ == "__main__":
    main()
