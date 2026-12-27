"""Numerical, integration, and causal checks of the opt-in release."""

import hashlib, shutil, tempfile, subprocess, unittest, contextlib, types
from release_test import *
from tools.native_joint import stereo_fit, run_online
from tools.native_joint.motion_scale import MotionScale
from unittest.mock import patch
from types import SimpleNamespace
import csv


class Checks(unittest.TestCase):
    def test_patch(self):
        path = Path("TWIG-stereo-guard.patch").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            shutil.copytree(e.src / "tools", src / "tools")
            subprocess.run(["git", "init", "-q"], cwd=src, check=True)
            for args in (["--check"], []):
                subprocess.run(["git", "apply", *args, str(path)], cwd=src, check=True)
            files = list(Path("release/tools").rglob("*.py"))
            for p in files:
                self.assertEqual((src / p.relative_to("release")).read_bytes(), p.read_bytes())
            self.assertGreaterEqual(len(files), 7)

    def test_cli_wiring(self):
        opts = [
            "run_online",
            "--entry",
            "entry.py",
            "--gyro-config",
            "release.py",
            "--measurement-config",
            "release.py",
            "--out",
            "unused-not-created",
        ]
        for args in [["--stereo-guard"], ["--stereo-guard", "--right", "data"]]:
            with (
                patch.object(sys, "argv", opts + args + ["--"]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ex,
            ):
                run_online.main()
            self.assertEqual(ex.exception.code, 2)
        cuda = SimpleNamespace(
            get_device_properties=lambda i: SimpleNamespace(total_memory=8 * 2**30),
            set_per_process_memory_fraction=lambda *args, **kw: None,
        )
        for flag in ([], ["--stereo-guard"]):
            with (
                patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
                patch.object(
                    sys,
                    "argv",
                    opts + flag + ["--profile", "balanced-observer", "--right", "data", "--"],
                ),
                patch.object(run_online, "run") as entry,
            ):
                run_online.main()
                self.assertEqual(entry.call_args.args[2].get("stereo_guard", False), bool(flag))

    def test_consumer(self):
        # Only the stereo reader and accelerator adapter are stubs.
        dummy = types.ModuleType("tools.native_joint.online_tracker")
        dummy.install = None
        with patch.dict(sys.modules, {dummy.__name__: dummy}):
            from tools.native_joint.online_runtime import Session
        with self.assertRaises(ValueError):
            Session(None, None, None, None, iterations=1, stereo_guard=True)
        a = e.read("m3ed")
        tuning = streaming.StreamTuning(**e.lock["parameters"]["stream_tuning"])
        s = streaming.PoseStream(a["T"], a["K"], a["stamps"], a["rates"], a["acc"], tuning=tuning)
        session = Session.__new__(Session)
        session.parameters = {}
        session.stereo_guard = True
        session.right = "test"
        session.callback = SimpleNamespace(consumer=SimpleNamespace(stream=s))
        with patch.object(stereo_input, "StereoReader", return_value=SimpleNamespace(fb=63.0)):
            session.set_source(None)
        self.assertEqual(
            session.parameters["stereo_guard"],
            dict(fb=63.0, limit=0.20, band=0.30, threshold=0.005),
        )
        s.push(a["native"][0], a["projected"][0], None, lambda: None)
        with self.assertRaises(RuntimeError):
            s.enable_stereo_guard(50.0)

    def test_sign_and_rank(self):
        rng = np.random.default_rng(16)
        K = np.array([[520.0, 0, 320.0], [0, 520.0, 200.0], [0, 0, 1.0]])
        x = rng.uniform(-0.35, 0.35, (220, 2))
        A = x * 520 + K[:2, 2]
        for flat in (False, True):
            d = rng.uniform(4.0, 25.0, len(x)) if not flat else np.full(len(x), 10.0)
            rays = np.c_[x, np.ones(len(x))]
            q = np.array([0.005, -0.002, -0.010])
            Y = rays + d[:, None] * q
            B = 520 * Y[:, :2] / Y[:, 2:] + K[:2, 2]
            for offset in (-0.6, 0.6):
                v = stereo_fit.fit(A, B, d - offset, K, np.eye(3))
                if flat:
                    self.assertIsNone(v)
                    continue
                self.assertAlmostEqual(v[0], offset, places=5)
                self.assertGreater(v[2], 0.0)
        self.assertIsNone(stereo_fit.fit(A, A, d, K, np.eye(3)))

    def test_gaps(self):
        h = metric_stereo.History()
        z = np.tile(np.array([1.5, 50.0, 0.25]), (4, 1))
        mono = z.copy()
        mono[1::2] = np.nan
        for t in range(10):
            self.assertEqual(h.update(t, mono, 0.2, 0.3), (0.0, 0.0))
        for t in range(10, 14):
            out = h.update(t, z, 0.2, 0.3)
        self.assertEqual(out, (-0.2, -0.2))
        self.assertEqual(h.update(25, mono, 0.2, 0.3), (0.0, 0.0))
        for f in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                metric_stereo.StereoGuard(f)
        guard = metric_stereo.StereoGuard(60.0)
        for t in ([], [1, 2, 2], [0, np.nan, 2]):
            with self.assertRaises(ValueError):
                guard.update(None, t, None, None, None, None)
        guard.all_points = h
        h.update(26, z, 0.2, 0.3)
        self.assertEqual(guard.update(None, [29.0, 29.1, 29.2], None, None, None, None), (0.0, 0.0))
        self.assertFalse(guard.all_points.items)

    def test_imu(self):
        x = [
            SimpleNamespace(
                time=t,
                velocity=np.array([t, 0.0, 0.0]),
                force_mean=np.array([3 * t, 2 * t + 8, 0.0]),
            )
            for t in np.arange(0.0, 3.0, 0.24)
        ]
        self.assertLess(MotionScale._measure(x)[1], 1.0e-10)
        self.assertEqual(metric_stereo.supported(0.03, 0.05, -0.1, 0.005), 0.03)
        self.assertAlmostEqual(metric_stereo.supported(0.03, 0.05, 0.005, 0.005), 0.04)
        self.assertIsNone(
            metric_stereo.camera_rotation(
                0.0, 0.11, np.array([0.0, 0.1]), np.zeros((2, 3)), np.eye(4)
            )
        )

    def test_prefix(self):
        D, v = read("sand")
        g = metric_stereo.StereoGuard(cams["sand"][0])
        base = np.load("paths/sand-release-extended20.npz")["targets"]
        cutoff = int(np.flatnonzero(abs(base[:, 0]) > 0.01)[0]) + 20
        out = []
        for i in range(cutoff):
            t = D["t"][2 * i : 2 * i + 3]
            end = D["stamps"].searchsorted(t[-1], side="right")
            out.append(g.update(v[i], t, D["stamps"][:end], D["rates"][:end], D["T"], D["K"]))
        np.testing.assert_allclose(out, base[:cutoff], rtol=0.0, atol=1.0e-10)

    def test_rgbd(self):
        rows = []
        for n in ("park", "garden", "grass1", "grass2", "rough"):
            a = load(n)
            p = e.window(a, "B0")
            x, y = e.validate(p, a["live"])
            rows.append(dict(route=n, **e.score(a, p), maximum_m=x, maximum_rad=y))
        save("rgbd-check.csv", rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
