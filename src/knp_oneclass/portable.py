"""Версионированный контейнер для переноса V1–V3 без обучающих данных."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .hybrid import HybridSNN
from .oneclass_snn import OneClassSNN
from .population import PopulationSNN

KINDS = {OneClassSNN: "prototype", PopulationSNN: "population", HybridSNN: "hybrid"}
PROFILE = {
    "format": "knp-oneclass",
    "version": 1,
    "target": "altai-2",
    "protocol": "oneclass_runner-v1",
}


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _load_json(raw):
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Повторяющийся ключ JSON")
        return obj

    # Как в Boost.JSON: считаем объекты и массивы, включая корневой объект.
    def check_depth(value, remaining):
        if not isinstance(value, (dict, list)):
            return
        if not remaining:
            raise ValueError("Превышена глубина JSON")
        for child in value.values() if isinstance(value, dict) else value:
            check_depth(child, remaining - 1)

    data = json.loads(raw, object_pairs_hook=unique_object)
    check_depth(data, 32)
    return data


def _checks(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def export_model(model, path, *, metadata=None):
    if (
        Path(path).suffix != ".knpmodel"
        or type(model) not in KINDS
        or not hasattr(model, "threshold_")
    ):
        raise ValueError("Нужна обученная V1–V3 и расширение .knpmodel")
    kind = KINDS[type(model)]
    if kind == "prototype":
        encoder = {"offset": float(model.x_offset_)}
        weights = model.weights_int_
        levels = np.asarray(model.activation_threshold)
    else:
        encoder = {
            "center": model.center.tolist(),
            "scale": model.scale.tolist(),
            "missing": model.missing,
        }
        if kind == "hybrid":
            encoder["width"] = model.width_.tolist()
        weights, levels = model.weights, model.levels
    arch = {
        "kind": kind,
        "steps": int(model.steps),
        "features": weights.shape[1] // (3 if kind == "hybrid" else 1),
        "neurons": len(weights),
    }
    if not isinstance(model.steps, (int, np.integer)) or isinstance(model.steps, bool):
        raise ValueError("steps")
    _validate(arch, encoder, model.threshold_, weights, levels)
    buf = io.BytesIO()
    np.savez(buf, weights=weights.astype("<i2"), levels=levels.astype("<u2"))
    files = {
        "manifest.json": _json(dict(PROFILE, metadata={} if metadata is None else metadata)),
        "architecture.json": _json(arch),
        "encoder.json": _json(encoder),
        "calibration.json": _json({"threshold": float(model.threshold_)}),
        "weights.npz": buf.getvalue(),
    }
    files["checksums.json"] = _json(_checks(files))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for key, value in files.items():
            z.writestr(key, value)

    raw = out.getvalue()
    _decode(raw)
    with Path(path).open("xb") as dest:
        dest.write(raw)


_CAP = 2 * 1024 * 1024
_FILES = {
    "manifest.json",
    "architecture.json",
    "calibration.json",
    "encoder.json",
    "weights.npz",
    "checksums.json",
}


def _unpack(raw, names):
    if len(raw) > _CAP:
        raise ValueError("Слишком большой контейнер")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Неверный состав контейнера")
        if any(
            i.compress_type != zipfile.ZIP_STORED
            or i.file_size != i.compress_size
            or i.flag_bits & 1
            or i.file_size > _CAP
            for i in z.infolist()
        ):
            raise ValueError("Допускается только несжатый ZIP")
        return {name: z.read(name) for name in names}


def _array(raw, dtype):
    # Не выделяем память по форме из недоверенного заголовка NPY.
    stream = io.BytesIO(raw)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Версия NPY")
    shape, fortran, dt = np.lib.format.read_array_header_1_0(stream)
    if (
        dt != np.dtype(dtype)
        or len(shape) > 2
        or any(type(n) is not int or not 1 <= n <= 2048 for n in shape)
    ):
        raise ValueError("Формат массива")
    return (
        np.frombuffer(stream.read(), dtype=dt)
        .reshape(shape, order="F" if fortran else "C")
        .astype(np.int64)
    )


def _validate(arch, enc, cut, w, h):
    if set(arch) != {"kind", "steps", "neurons", "features"} or arch["kind"] not in KINDS.values():
        raise ValueError("Архитектура")
    kind = arch["kind"]
    hybrid = kind == "hybrid"
    first = kind == "prototype"
    t, n, d = arch["steps"], arch["neurons"], arch["features"]
    if not all(type(i) is int and i > 0 for i in (t, n, d)):
        raise ValueError("Размерность")
    cols = d * (3 if hybrid else 1)
    if (
        cols > 2048
        or n + 3 * hybrid > 192
        or t > 65535
        or t * cols > 32_000_000
        or (hybrid and n % 2)
        or (not first and not 2 <= d <= 512)
        or w.shape != (n, cols)
        or h.shape != (() if first else (n,))
    ):
        raise ValueError("Несовместимо с ограничениями oneclass_runner")
    if (
        w.dtype.kind not in "iu"
        or h.dtype.kind not in "iu"
        or (w < 0).any()
        or (w > 255).any()
        or (h < 1).any()
        or (h > 65535).any()
        or np.any(w.astype(np.int64).sum(axis=1) + h.astype(np.int64) > 32767)
    ):
        raise ValueError("Веса, пороги или запас заряда за пределами профиля AltAI-2")
    if (
        isinstance(cut, bool)
        or not isinstance(cut, (int, float, np.integer, np.floating))
        or not 0 <= cut <= (3 if hybrid else n) * t + 1
        or (not first and (cut < 1 or int(cut) != cut))
    ):
        raise ValueError("Порог решения")
    if first:
        if (
            set(enc) != {"offset"}
            or type(enc["offset"]) not in (float, int)
            or not np.isfinite(float(enc["offset"]))
        ):
            raise ValueError("Смещение")
        return
    vectors = {"center", "scale"} | ({"width"} if hybrid else set())
    if set(enc) != vectors | {"missing"} or enc["missing"] not in ("median", "raise"):
        raise ValueError("Кодировщик")
    for key in vectors:
        values = enc[key]
        if not isinstance(values, list) or any(type(x) not in (int, float) for x in values):
            raise ValueError("Параметры кодировщика")
        a = np.asarray(values)
        if (
            a.shape != (d,)
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or (key != "center" and (a <= 0).any())
        ):
            raise ValueError("Параметры кодировщика")


def load_portable(path):
    return _read(path)[0]


def inspect_model(path):
    """Проверить контейнер и вернуть описание без матрицы весов."""
    return _read(path)[1]


def _read(path):
    with Path(path).open("rb") as src:
        raw = src.read(_CAP + 1)
    try:
        return _decode(raw)
    except (
        zipfile.BadZipFile,
        KeyError,
        TypeError,
        OverflowError,
        EOFError,
        RecursionError,
        NotImplementedError,
        IndexError,
    ) as exc:
        raise ValueError("Повреждён контейнер .knpmodel") from exc


def _decode(raw):
    files = _unpack(raw, _FILES)
    checks = _load_json(files.pop("checksums.json"))
    if _checks(files) != checks:
        raise ValueError("Не совпадает SHA-256")
    manifest = _load_json(files["manifest.json"])
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("metadata"), dict)
        or _json({k: v for k, v in manifest.items() if k != "metadata"}) != _json(PROFILE)
    ):
        raise ValueError("Профиль или версия модели не поддерживается")
    arch = _load_json(files["architecture.json"])
    enc = _load_json(files["encoder.json"])
    cal = _load_json(files["calibration.json"])
    if not all(isinstance(i, dict) for i in (arch, enc, cal)) or set(cal) != {"threshold"}:
        raise ValueError("Структура модели")
    cut = cal["threshold"]
    arrays = _unpack(files["weights.npz"], {"weights.npy", "levels.npy"})
    w = _array(arrays["weights.npy"], "<i2")
    h = _array(arrays["levels.npy"], "<u2")
    _validate(arch, enc, cut, w, h)
    model: OneClassSNN | HybridSNN | PopulationSNN
    kind = arch["kind"]
    if kind == "prototype":
        model = OneClassSNN(n_prototypes=len(w), steps=arch["steps"], activation_threshold=int(h))
        model.x_offset_ = enc["offset"]
        model.weights_int_ = w
    else:
        if kind == "hybrid":
            model = HybridSNN(
                n_prototypes=len(w) // 2, time_steps=arch["steps"], missing=enc["missing"]
            )
            model.width_ = np.array(enc["width"])
        else:
            model = PopulationSNN(missing=enc["missing"])
        model.center = np.array(enc["center"])
        model.scale = np.array(enc["scale"])
        model.weights, model.levels = w, h
        model.steps = arch["steps"]
    model.threshold_ = cut
    return model, dict(manifest=manifest, architecture=arch, calibration=cal)
