"""Контракт CLI. Python нужен тесту и экспортёру, но не исполняемому файлу."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from knp_oneclass import create_model


@unittest.skipUnless(os.getenv("KNP_NATIVE") or shutil.which("knp-runtime"), "соберите knp-runtime")
class Native(unittest.TestCase):
    def setUp(self):
        self.bin = os.getenv("KNP_NATIVE", "knp-runtime")
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "detector.knpmodel"
        self.x = np.random.default_rng(458).normal(size=(64, 8))

    def test_profile(self):
        import json

        from knp_oneclass import prepare_deployment

        m = create_model("population").fit(self.x)
        m.export(self.path)
        profile = self.path.with_suffix(".json")
        conf = prepare_deployment(self.path, self.x[:5], profile, runtime=self.bin, max_batch=2)
        self.assertEqual(conf["batch"], 2)
        cmd = [self.bin, str(self.path), "--profile", str(profile)]
        data = "".join(",".join(map(str, row)) + "\n" for row in self.x[:5])
        proc = subprocess.run(cmd, input=data, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        self.assertEqual(
            [int(line.split(",")[1]) for line in proc.stdout.splitlines()],
            m.decision_function(self.x[:5], "numpy").tolist(),
        )
        for key in ("model", "runtime", "library"):
            profile.write_text(json.dumps({**conf, key: "bad"}))
            self.assertNotEqual(
                subprocess.run(
                    cmd, input="", capture_output=True, text=True, timeout=10
                ).returncode,
                0,
            )

    def test_profile_backend_replaced_before_first_row(self):
        import hashlib
        import json
        import time

        from knp_oneclass.oneclass_snn import BACKEND_ALTAI

        # Redirect only a private executable's fixed library path, preserving ELF offsets.
        root = self.path.parent
        runtime = root / "runtime"
        name = b"./backend.so"
        image = Path(shutil.which(self.bin)).read_bytes()
        self.assertTrue(BACKEND_ALTAI.encode() in image)
        runtime.write_bytes(
            image.replace(BACKEND_ALTAI.encode(), name.ljust(len(BACKEND_ALTAI), b"\0"))
        )
        runtime.chmod(0o700)
        library = root / "backend.so"
        shutil.copyfile(BACKEND_ALTAI, library)
        m = create_model("population").fit(self.x)
        m.export(self.path)
        profile = root / "profile"
        files = dict(model=self.path, runtime=runtime, library=library)
        hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
        profile.write_text(json.dumps(dict(version=1, batch=1, **hashes)))
        cmd = [runtime, self.path, "--profile", profile]
        with subprocess.Popen(
            cmd, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc:
            try:
                # stream redirects stdout only after checked_batch, before reading stdin.
                fd = Path(f"/proc/{proc.pid}/fd")
                deadline = time.monotonic() + 10
                while not (fd / "1").samefile(fd / "2"):
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                bad = root / "invalid"
                bad.write_bytes(b"not a library")
                bad.replace(library)
                row = ",".join(map(str, self.x[0])) + "\n"
                out, err = proc.communicate(row.encode(), timeout=120)
            finally:
                proc.kill()
        self.assertEqual(proc.returncode, 0, err[-500:])
        self.assertEqual(int(out.split(b",")[1]), m.decision_function(self.x[:1], "numpy")[0])

    def test_load(self):
        create_model("population").fit(self.x).export(self.path)
        p = subprocess.run(
            [self.bin, str(self.path), "--check"], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("population", p.stdout)
        data = self.path.read_bytes()
        for bad in (data[:-20], data.replace(b"population", b"populatioX")):
            self.path.write_bytes(bad)
            self.assertNotEqual(
                subprocess.run(
                    [self.bin, str(self.path), "--check"], capture_output=True, timeout=10
                ).returncode,
                0,
            )

    def test_stream(self):
        for kind in ["prototype", "population", "hybrid"]:
            with self.subTest(kind=kind):
                path = self.path.with_name(kind + ".knpmodel")
                options = {} if kind == "prototype" else {"missing": "median"}
                m = create_model(kind, **options).fit(self.x[:40])
                m.export(path)
                x = self.x[40:49].copy()
                x[2] = x[0]
                x[4] += 10
                x[-1] = x[0]
                if options:
                    x[3, 2] = np.nan
                wanted = m.decision_function(x, "numpy")
                rows = [",".join(map(str, row)) for row in x]
                data = "\n".join(rows[:3] + [""] + rows[3:]) + "\n"
                p = subprocess.run(
                    [self.bin, str(path), "--batch", "4"],
                    input=data,
                    text=True,
                    capture_output=True,
                    timeout=90,
                )
                self.assertEqual(p.returncode, 0, p.stderr[-500:])
                expected = [
                    f"{1 if score >= m.threshold_ else -1},{int(score)}" for score in wanted
                ]
                self.assertEqual(p.stdout.splitlines(), expected)

    def test_invalid_csv(self):
        create_model("population").fit(self.x).export(self.path)
        for line in ["1,2", "1,2,3,4,5,6,7,inf", "1,2,3,4,5,6,7,", "1,2,3,4,5,6,7,8e"]:
            p = subprocess.run(
                [self.bin, str(self.path)], text=True, input=line, capture_output=True, timeout=10
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(p.stdout)

    def test_live(self):
        import select

        model = create_model("population").fit(self.x[:40])
        model.export(self.path)
        with subprocess.Popen(
            [self.bin, str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as p:
            try:
                for row in self.x[[40, 41, 40]]:
                    p.stdin.write(",".join(map(str, row)) + "\n")
                    p.stdin.flush()
                    self.assertTrue(select.select([p.stdout], [], [], 30)[0])
                    expected = int(model.decision_function(row[None, :], "numpy")[0])
                    self.assertEqual(
                        p.stdout.readline().strip(),
                        f"{1 if expected >= model.threshold_ else -1},{expected}",
                    )
                    self.assertIsNone(p.poll())
                p.stdin.close()
                self.assertEqual(p.wait(timeout=10), 0)
            finally:
                if p.poll() is None:
                    p.kill()
