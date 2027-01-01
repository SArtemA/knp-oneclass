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
