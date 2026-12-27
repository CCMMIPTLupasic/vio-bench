"""Build the opt-in patch against the pinned source snapshot."""

from pathlib import Path
import shutil, difflib

out = Path(__file__).resolve().parent
snap = out.parent / "twig-velocity-20261217/observer"


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


target = out / "release"


def build():
    if not (target / "tools").exists():
        shutil.copytree(
            snap / "tools", target / "tools", ignore=shutil.ignore_patterns("__pycache__")
        )
    rel = Path("tools/native_joint")
    patch = ""

    def write(name, s):
        nonlocal patch
        orig = snap / rel / name
        text = orig.read_text() if orig.exists() else ""
        compile(s, name, "exec")
        (target / rel / name).write_text(s)
        patch += "".join(
            difflib.unified_diff(
                text.splitlines(True),
                s.splitlines(True),
                fromfile="a/" + str(rel / name) if orig.exists() else "/dev/null",
                tofile="b/" + str(rel / name),
            )
        )

    st = (snap / rel / "streaming.py").read_text()
    st = swap(
        st,
        "        self.closed = False",
        '''        self.closed = False
        self.stereo_guard = None

    def enable_stereo_guard(self, fb, *, limit=.20, band=.30, threshold=.005):
        """Call before the first frame. fb in px*m, after stereo calibration."""
        from .metric_stereo import StereoGuard
        if self.joint is not None or self.window is None or self.closed:
            raise RuntimeError("Enable before the first frame with the velocity window active")
        guard = StereoGuard(fb, limit=limit, band=band)
        self.window.enable_acceleration_gate(threshold)
        self.stereo_guard = guard''',
    )
    st = swap(
        st,
        "        rows, stats = self.joint.step",
        """        if self.stereo_guard is not None:
            self.window.stereo_cue = self.stereo_guard.update(
                points, [pose[0] for pose in poses], self.course.stamps,
                self.course.omega, self.T, self.K)
        rows, stats = self.joint.step""",
    )
    write("streaming.py", st)
    w = (snap / rel / "velocity_window.py").read_text()
    w = swap(
        w,
        "    normal: np.ndarray",
        "    normal: np.ndarray\n    stereo: tuple = (0., 0.)\n    scale_column: object = None",
    )
    w = swap(
        w,
        "    H[:4, :4] += np.linalg.inv(_prior(covariance, gain))\n    return _Node(t, q, gyro, velocity, force_mean, H)",
        """    precision = np.linalg.inv(_prior(covariance, gain))
    H[:4, :4] += precision
    return _Node(t, q, gyro, velocity, force_mean, H, scale_column=precision[:, 3])""",
    )
    w = swap(w, "def _solve(nodes, pairs):", "def _solve(nodes, pairs, means=None):")
    w = swap(
        w,
        "    U = U.reshape(7*n, 10)",
        """    if means is not None:
        # Change only the mean of [rotation increments, fractional scale].
        U[:, :4, 9] += np.stack([u.scale_column * mu for u, mu in zip(nodes, means)])
    U = U.reshape(7*n, 10)""",
    )
    w = swap(w, "    count: int = 1", "    count: int = 1\n    limit: float = .10")
    w = w.replace(
        "self.total / self.count, -.1, .1", "self.total / self.count, -self.limit, self.limit"
    )
    w = swap(
        w,
        "        self.gravity = GravityWindow",
        """        self.stereo_cue = (0., 0.)
        self.scale_motion = None
        self.current_limit = .10
        self.gravity = GravityWindow""",
    )
    w = swap(
        w,
        "    def _anchor(self, row):",
        """    def enable_acceleration_gate(self, threshold):
        from .motion_scale import MotionScale
        if not np.isfinite(threshold) or threshold <= 0.:
            raise ValueError("Expected positive motion gate threshold")
        self.scale_motion = MotionScale()
        self.scale_threshold = threshold

    def _anchor(self, row):""",
    )
    w = swap(
        w,
        "        dt = row[0] - self.previous[0]",
        "        self.current_limit = .10\n        dt = row[0] - self.previous[0]",
    )
    w = swap(
        w,
        "            self.nodes.clear()",
        """            if self.scale_motion is not None:
                self.enable_acceleration_gate(self.scale_threshold)
            self.nodes.clear()""",
    )
    w = swap(
        w,
        "        self.nodes.append(node)",
        "        node.stereo = self.stereo_cue\n        self.nodes.append(node)",
    )
    w = swap(
        w,
        "        return _solve(self.nodes, self.pairs)",
        """        if self.scale_motion is not None:
            from .metric_stereo import supported
            bias = self.scale_motion.update(self.nodes)
            means = [supported(*n.stereo, bias, self.scale_threshold) for n in self.nodes]
            self.current_limit = max(.10, abs(means[-1]))
            return _solve(self.nodes, self.pairs, means)
        return _solve(self.nodes, self.pairs)""",
    )
    w = w.replace(
        "_Step(step1 + step2, scale)", "_Step(step1 + step2, scale, limit=self.current_limit)"
    ).replace("np.clip(scale, -.1, .1)", "np.clip(scale, -self.current_limit, self.current_limit)")
    write("velocity_window.py", w)
    cli = (snap / rel / "run_online.py").read_text()
    cli = swap(
        cli,
        '    parser.add_argument("--right",',
        """    parser.add_argument("--stereo-guard", action="store_true",
                        help="Enable KLT scale observations for balanced-observer with live stereo")
    parser.add_argument("--right",""",
    )
    cli = swap(
        cli,
        "    if not a.right and a.stereo_prefetch != 1:",
        """    if a.stereo_guard and (not a.right or a.profile != "balanced-observer"):
        parser.error("--stereo-guard requires --right and --profile balanced-observer")
    if not a.right and a.stereo_prefetch != 1:""",
    )
    cli = swap(
        cli,
        '    flags = {"--out":',
        """    if a.stereo_guard:
        options["stereo_guard"] = True
    flags = {"--out":""",
    )
    write("run_online.py", cli)
    rt = (snap / rel / "online_runtime.py").read_text()
    rt = swap(
        rt,
        "                 stereo_prefetch=1, stream_tuning=None):",
        """                 stereo_prefetch=1, stream_tuning=None, stereo_guard=False):
        if stereo_guard and (not right or not (stream_tuning or {}).get("tilt_observer")):
            raise ValueError("Stereo scale requires a right camera and the Observer window")
        self.stereo_guard = stereo_guard""",
    )
    rt = swap(
        rt,
        "            self.stereo = StereoReader(rgbd, self.right)",
        """            self.stereo = StereoReader(rgbd, self.right)
            if self.stereo_guard:
                # The reader checks fB against the rectified camera manifest.
                stream = self.callback.consumer.stream
                stream.enable_stereo_guard(self.stereo.fb)
                guard = stream.stereo_guard
                self.parameters["stereo_guard"] = dict(
                    fb=guard.fb, limit=guard.limit, band=guard.band,
                    threshold=stream.window.scale_threshold)""",
    )
    write("online_runtime.py", rt)
    for name in ("stereo_fit.py", "motion_scale.py", "metric_stereo.py"):
        write(name, (out / "addon" / name).read_text())
    (out / "TWIG-stereo-guard.patch").write_text(patch)


if __name__ == "__main__":
    build()
