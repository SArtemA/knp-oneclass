import numpy as np
import pytest


@pytest.mark.parametrize("target", ["runtime", "model", "library"])
def test_preflight_replaced_and_restored(tmp_path, monkeypatch, target):
    import hashlib
    import subprocess
    from types import SimpleNamespace

    from knp_oneclass import deployment

    model = tmp_path / "model"
    library = tmp_path / "library"
    model.write_bytes(b"model")
    library.write_bytes(b"library")
    monkeypatch.setattr(deployment, "BACKEND_ALTAI", library)
    reference = SimpleNamespace(threshold_=1, decision_function=lambda x, backend: np.ones(len(x)))

    def load(path):
        from pathlib import Path

        assert Path(path).read_bytes() == b"model"
        return reference

    monkeypatch.setattr(deployment, "load_portable", load)
    runtime = tmp_path / "runtime"
    replacement = tmp_path / "replacement"
    for path, limit in ((runtime, 1), (replacement, 2)):
        path.write_text(
            '#!/bin/sh\nif [ "$2" = --check ]; then echo max_batch=2; exit; fi\n'
            'test "$(cat "$1")" = model || exit 1\n'
            f'if [ "{target}" = library ]; then\n'
            '  test "$2" = --probe-fd && test "$(cat /proc/self/fd/$3)" = library || exit 1\n'
            "fi\n"
            f'for n do :; done\nwhile read row; do echo "1,$((n <= {limit}))"; done\n'
        )
        path.chmod(0o700)
    victim = tmp_path / target
    original = tmp_path / "original"
    original.hardlink_to(victim)
    run = subprocess.run

    def swap(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if "--check" in cmd:
            replacement.replace(victim)
        elif cmd[-1] == "2":
            original.replace(victim)
        return result

    monkeypatch.setattr(subprocess, "run", swap)
    profile = deployment.prepare_deployment(model, [[1]], tmp_path / "profile", runtime=runtime)
    assert profile["runtime"] == hashlib.sha256(runtime.read_bytes()).hexdigest()
    assert profile["batch"] == 1


@pytest.mark.parametrize("closed", [(0,), (0, 1, 2)])
def test_preflight_closed_stdio(tmp_path, closed):
    import subprocess
    import sys

    (tmp_path / "model").write_bytes(b"model")
    (tmp_path / "library").write_bytes(b"library")
    runtime = tmp_path / "runtime"
    runtime.write_text(
        '#!/bin/sh\nif [ "$2" = --check ]; then echo max_batch=1; exit; fi\n'
        'test "$(cat "$1")" = model || exit 1\n'
        'test "$(cat /proc/self/fd/$3)" = library || exit 1\n'
        'while read row; do echo "1,1"; done\n'
    )
    runtime.chmod(0o700)
    # Close descriptors only in a separate interpreter, after imports.
    script = """
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from knp_oneclass import deployment

root = Path(sys.argv[1])
deployment.BACKEND_ALTAI = root / "library"
deployment.load_portable = lambda path: SimpleNamespace(
    threshold_=1, decision_function=lambda x, backend: np.ones(len(x))
)
for fd in sys.argv[2:]:
    os.close(int(fd))
profile = deployment.prepare_deployment(
    root / "model", [[1]], root / "profile", runtime=root / "runtime", timeout=5
)
assert profile["batch"] == 1
"""
    subprocess.run([sys.executable, "-c", script, tmp_path, *map(str, closed)], check=True)


def test_position_loss_and_tail():
    from knp_oneclass.deployment import _select

    def probe(ids, n):
        result = expected[ids].copy()
        result[np.arange(len(ids)) % n >= 9, 1] = 0
        return result

    expected = np.array([[1, 73], [-1, 1], [1, 70]])
    assert _select(expected, 12, probe) == 9
    with pytest.raises(ValueError, match="пакете 1"):
        _select(expected, 12, lambda ids, n: -expected[ids])
    with pytest.raises(ValueError, match="спайк"):
        _select(np.array([[-1, 0]]), 12, probe)


def test_partial_size_and_same_labels():
    from knp_oneclass.deployment import _select

    expected = np.array([[1, 12], [1, 11]])

    def probe(ids, n):
        actual = expected[ids].copy()
        if n == 3:
            actual[-1, 1] -= 1
        return actual

    assert _select(expected, 5, probe) == 2


def test_binary_runner_reduces_batch(monkeypatch):
    from types import SimpleNamespace

    from knp_oneclass import oneclass_snn as api

    calls = []

    def execute(cmd, *, input, capture_output):
        rows, _, _, _, _, batch = map(int, np.frombuffer(input, dtype="<u4", count=6))
        calls.append(batch)
        return SimpleNamespace(
            returncode=0,
            stdout=b"".join(
                b"KNP_SCORE 0\n" if i % batch >= 9 else b"KNP_SCORE 4\n" for i in range(rows)
            ),
        )

    monkeypatch.setattr(api, "_runner", lambda: "runner")
    monkeypatch.setattr(api.subprocess, "run", execute)
    monkeypatch.setenv("KNP_BATCH", "12")
    monkeypatch.setenv("KNP_REFERENCE", "0")
    result = api._run_backend(api.BACKEND_ALTAI, np.ones((1, 1), int), np.ones((25, 1)), 4, 1)
    np.testing.assert_array_equal(result, np.full(25, 4))
    assert calls[0] == 12 and calls[-1] == 9
