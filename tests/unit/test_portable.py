import json
import zipfile

import numpy as np
import pytest

from knp_oneclass import create_model, load_model


@pytest.mark.parametrize("kind", ["prototype", "population", "hybrid"])
def test_roundtrip(kind, tmp_path):
    x = np.random.default_rng(8).normal(size=(48, 8))
    model = create_model(
        kind, **({"adaptive": True, "missing": "median"} if kind == "hybrid" else {})
    ).fit(x[:30])
    if kind == "hybrid":
        x[30, 1] = np.nan
    path = tmp_path / "detector.knpmodel"
    model.export(path, metadata={"dataset": "Пример"})
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 6
        assert json.loads(z.read("manifest.json"))["metadata"]["dataset"] == "Пример"
    copy = load_model(path)
    assert copy.threshold_ == model.threshold_
    np.testing.assert_array_equal(
        copy.decision_function(x[30:], "numpy"), model.decision_function(x[30:], "numpy")
    )
    with pytest.raises(FileExistsError):
        model.export(path)


def _metadata(children):
    metadata = {"leaf": 1}
    for _ in range(children):
        metadata = {"child": metadata}
    return metadata


def test_json_depth_limit(tmp_path):
    model = create_model("population").fit(np.ones((12, 8)))
    path = tmp_path / "limit.knpmodel"
    # Manifest and metadata consume two of the 32 container levels.
    model.export(path, metadata=_metadata(30))
    load_model(path)
    bad = tmp_path / "deep.knpmodel"
    for metadata in (_metadata(31), _metadata(40), {"items": [_metadata(29)]}):
        with pytest.raises(ValueError):
            model.export(bad, metadata=metadata)
        assert not bad.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 2),
        ("metadata", _metadata(40)),
        ("duplicate_metadata", _metadata(40)),
        ("target", "cpu"),
        ("steps", 65536),
        ("features", 2049),
        ("neurons", 0),
        ("scale", [0] * 8),
        ("scale", [True] + [1.0] * 7),
        ("center", [False] + [0] * 7),
        ("threshold", -1),
        ("extra", None),
        ("corrupt", None),
        ("nested", None),
    ],
)
def test_reject_bad_container(tmp_path, field, value):
    import hashlib

    path = tmp_path / "valid.knpmodel"
    create_model("population").fit(np.ones((12, 8))).export(path)
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist() if n != "checksums.json"}
    if field == "extra":
        files["../unexpected"] = b""
    elif field == "nested":
        files["weights.npz"] = b"invalid"
    elif field == "duplicate_metadata":
        # The original metadata would overwrite the over-depth value before validation.
        manifest = files["manifest.json"]
        files["manifest.json"] = b'{"metadata":' + json.dumps(value).encode() + b"," + manifest[1:]
    elif field != "corrupt":
        for name in files:
            if name.endswith(".json") and field in (obj := json.loads(files[name])):
                obj[field] = value
                files[name] = json.dumps(obj).encode()
                break
        else:
            pytest.fail(field)
    files["checksums.json"] = json.dumps(
        {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    ).encode()
    if field == "corrupt":
        files["encoder.json"] += b" "
    out = tmp_path / "bad.knpmodel"
    with zipfile.ZipFile(out, "w") as z:
        for n, v in files.items():
            z.writestr(n, v)
    with pytest.raises(ValueError):
        load_model(out)


def test_export_checks_before_cast(tmp_path):
    path = tmp_path / "bad.knpmodel"
    model = create_model("population")
    with pytest.raises(ValueError):
        model.export(path)
    model.fit(np.ones((20, 8)))
    model.weights[0, 0] = 65537
    with pytest.raises(ValueError):
        model.export(path)
    assert not path.exists()


def test_cli(tmp_path, capsys):
    from knp_oneclass.cli import main

    x = np.random.default_rng(12).normal(size=(32, 8))
    csv = str(tmp_path / "x.csv")
    np.savetxt(csv, x, delimiter=",")
    npz = str(tmp_path / "old.npz")
    create_model("hybrid").fit(x).save(npz)
    out = str(tmp_path / "out.knpmodel")
    assert main(["export", npz, "--output", out]) == 0
    assert main(["inspect", out]) == 0
    assert json.loads(capsys.readouterr().out)["architecture"]["features"] == 8
    for cmd, opts in [("train", ["--architecture", "population"]), ("calibrate", ["--model", out])]:
        path = str(tmp_path / (cmd + ".knpmodel"))
        assert main([cmd, csv, *opts, "--output", path]) == 0
        assert load_model(path).threshold_ > 0
