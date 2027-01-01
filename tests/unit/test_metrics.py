import numpy as np
import pytest

from knp_oneclass import AutoML
from knp_oneclass.calibration import choose_cut


def test_metrics():
    from knp_oneclass import anomaly_metrics

    r = anomaly_metrics([-1, -1, 1, 1], [-1, 1, 1, 1], [0, 1, 1, 2])
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (1, 0, 2, 1)
    assert r["f2"] == pytest.approx(5 / 9) and r["recall"] == 0.5 and r["precision"] == 1
    assert r["roc_auc"] == 0.875 and r["ap"] == pytest.approx(5 / 6)
    assert r["pr_auc"] == pytest.approx(11 / 12)
    with pytest.raises(ValueError):
        anomaly_metrics([1, 1], [1, 1])


def test_cut():
    x = np.array([1, 4, 4, 7])
    y = np.array([-1, -1, 1, 1])
    assert choose_cut(x, y, 0.1) == 5
    assert choose_cut(x, y, 0.1, objective="balanced_accuracy") == 2
    assert choose_cut(x, y, 0.1, objective="recall", constraints={"fpr": 0.49}) == 2
    assert choose_cut(x, y, 0.1, objective="recall", constraints={"fpr": 0.5}) == 5
    with pytest.raises(ValueError):
        choose_cut(np.zeros(4), y, 0.1, constraints={"fpr": 0.1})


def test_cut_large_integer_beta():
    scores = [1] * 8 + [2]
    labels = [-1] * 8 + [1]
    assert choose_cut(scores, labels, 0.1, objective="f_beta", beta=1073741824) == 2


def test_gate(monkeypatch):
    from knp_oneclass import PopulationSNN

    x = np.arange(32).reshape(16, 2)
    y = [-1, -1, 1, 1]

    def score(self, a, backend):
        return np.array([1, 2, 4, 5] if a[0, 0] == 16 else [1, 2, 2, 5])

    monkeypatch.setattr(PopulationSNN, "decision_function", score)
    opt = AutoML(architectures=["population"], objective="recall", constraints={"fpr": 0.1})
    with pytest.raises(ValueError, match="Нет пригодных"):
        opt.fit(x[:8], x[8:12], x[12:], y, y)
    assert opt.results_[0]["fpr"] == 0.5
    assert AutoML(architectures=["population"]).fit(
        x[:8], x[8:12], x[12:], y, y
    ).best_score_ == pytest.approx(10 / 11)


def test_cli_metrics(tmp_path, capsys):
    import json

    from knp_oneclass.cli import main

    y = tmp_path / "labels"
    p = tmp_path / "pred"
    y.write_text("-1\n1\n")
    p.write_text("label,score\n-1,1\n1,2\n")
    assert main(["metrics", str(p), "--labels", str(y)]) == 0
    assert json.loads(capsys.readouterr().out)["recall"] == 1


def test_grid_default():
    from knp_oneclass.model_selection import GridSearch

    assert GridSearch(None, {}).scoring == "f2"
