import numpy as np
import pytest

from knp_oneclass import create_model, load_model


def test_invalid_device():
    from knp_oneclass.training import training_backend

    assert training_backend("numpy", 32) == "numpy"
    for device, size in [("gpu", 32), ("cpu", 0), ("auto", True), ("numpy", -1)]:
        with pytest.raises(ValueError):
            training_backend(device, size)


def test_resolution(monkeypatch):
    torch = pytest.importorskip("torch")
    from knp_oneclass.training import training_backend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert training_backend("auto", 32).device == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        training_backend("cuda", 32)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["prototype", "population", "hybrid"])
def test_torch_fit(device, kind, tmp_path):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA недоступна")
    x = np.random.default_rng(12).normal(size=(117, 8))
    ref = create_model(kind).fit(x[:73])
    model = create_model(kind, device=device, batch_size=17).fit(x[:73])
    assert model.device_ == device
    assert model.threshold_ == ref.threshold_
    if kind == "prototype":
        np.testing.assert_array_equal(model.weights_int_, ref.weights_int_)
        assert model.activation_threshold == ref.activation_threshold
    else:
        np.testing.assert_array_equal(model.weights, ref.weights)
        np.testing.assert_array_equal(model.levels, ref.levels)
    path = tmp_path / "m.knpmodel"
    model.export(path)
    expected = ref.decision_function(x[73:], "numpy")
    np.testing.assert_array_equal(model.decision_function(x[73:], "torch"), expected)
    np.testing.assert_array_equal(load_model(path).decision_function(x[73:], "numpy"), expected)


def test_optional(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    x = np.random.default_rng(7).normal(size=(16, 8))
    create_model("hybrid").fit(x)
    with pytest.raises(RuntimeError, match="PyTorch"):
        create_model("hybrid", device="cpu").fit(x)


def test_search_and_cli(tmp_path):
    pytest.importorskip("torch")
    from knp_oneclass import AutoML
    from knp_oneclass.cli import main

    x = np.random.default_rng(8).normal(size=(90, 8))
    opt = AutoML(n_iter=3, device="cpu", batch_size=13).fit(x[:40], x[40:65], x[65:])
    assert opt.best_estimator_.device_ == "cpu"
    path = tmp_path / "x.csv"
    np.savetxt(path, x, delimiter=",")
    out = tmp_path / "out.knpmodel"
    assert (
        main(
            [
                "train",
                str(path),
                "--architecture",
                "hybrid",
                "--device",
                "cpu",
                "--batch-size",
                "11",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert load_model(out).threshold_ > 0
