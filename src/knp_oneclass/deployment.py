"""Проверка переносимой модели на целевой машине перед запуском AltAI-2."""

import hashlib
import io
import json
import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .oneclass_snn import BACKEND_ALTAI
from .portable import load_portable


def _select(expected, limit, probe):
    # A short final packet is also a real deployment configuration.
    active = int(expected[:, 1].argmax())
    if expected[active, 1] <= 0:
        raise ValueError("Для проверки нужны примеры со спайками")
    for n in range(1, limit + 1):
        ids = np.r_[np.full(n, active), np.arange(len(expected))]
        if not np.array_equal(probe(ids, n), expected[ids]):
            if n == 1:
                raise ValueError("Несовпадение AltAI-2 даже при пакете 1")
            return n - 1
    return limit


def _digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _identity(model, binary, library):
    return dict(version=1, model=_digest(model), runtime=_digest(binary), library=_digest(library))


def _pin(stack, path):
    fd = stack.enter_context(Path(path).open("rb")).fileno()
    if fd < 3:
        # subprocess redirects all three standard streams, even with pass_fds.
        import fcntl

        fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
        stack.callback(os.close, fd)
    return fd


def prepare_deployment(model_path, x, output, *, runtime="knp-runtime", max_batch=32, timeout=300):
    """Проверить все размеры до первого несовпадения и сохранить профиль AltAI-2."""
    if type(max_batch) is not int or not 1 <= max_batch <= 32:
        raise ValueError("max_batch: 1..32")
    data = np.asarray(x, dtype=float)
    if data.ndim != 2 or not 1 <= len(data) <= 256 or not np.isfinite(data).all():
        raise ValueError("Нужна конечная матрица из 1..256 строк")
    binary = shutil.which(str(runtime))
    if not binary:
        raise FileNotFoundError(runtime)
    # Pin immutable inodes, not names: a replacement can be undone between checks.
    with ExitStack() as stack:
        fds = tuple(_pin(stack, path) for path in (model_path, binary, BACKEND_ALTAI))
        keys = _identity(*(f"/proc/self/fd/{fd}" for fd in fds))
        batch = _calibrate(data, max_batch, timeout, fds)
        if _identity(model_path, binary, BACKEND_ALTAI) != keys:
            raise RuntimeError("Файлы изменились во время проверки")
    profile = dict(**keys, batch=batch)
    with Path(output).open("x", encoding="utf-8") as f:
        json.dump(profile, f)
    return profile


def _calibrate(data, max_batch, timeout, fds):
    model_path, binary, _ = (f"/proc/self/fd/{fd}" for fd in fds)
    model = load_portable(model_path)
    scores = model.decision_function(data, backend="numpy")
    expected = np.column_stack((np.where(scores >= model.threshold_, 1, -1), scores))

    def invoke(args, raw=b""):
        try:
            result = subprocess.run(
                [binary, model_path, *args],
                input=raw,
                capture_output=True,
                timeout=timeout,
                pass_fds=fds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Истекло время проверки AltAI-2") from exc
        if result.returncode:
            raise RuntimeError(result.stderr[-500:].decode(errors="replace"))
        return result.stdout

    info = invoke(["--check"]).decode().split()
    if not info or not info[-1].startswith("max_batch="):
        raise ValueError("Некорректный ответ --check")
    limit = int(info[-1].split("=")[1])
    if not 1 <= limit <= 32:
        raise ValueError("Недопустимый предел пакета")

    def probe(ids, n):
        buf = io.BytesIO()
        np.savetxt(buf, data[ids], delimiter=",", fmt="%.17g")
        raw = invoke(["--probe-fd", str(fds[2]), "--batch", str(n)], buf.getvalue())
        result = np.loadtxt(io.BytesIO(raw), delimiter=",", ndmin=2, comments=None)
        if result.shape != (len(ids), 2) or not np.isfinite(result).all():
            raise RuntimeError("Некорректный ответ AltAI-2")
        return result

    return _select(expected, min(max_batch, limit), probe)
