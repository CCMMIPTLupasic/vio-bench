from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "release"))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming, metric_stereo, velocity_window as vw
from experiment_offset import patch, save, score
from bounded import get_cues

assert str(Path.cwd() / "release") in str(streaming.__file__)


def trial(n, limit):
    a = load(n)
    f = dict(np.load(folder / (n + "-fit.npz")))
    expected = np.column_stack([get_cues(f["t"], f, limit, b, False) for b in (0.30, 0.0)])
    durations = []
    targets = []
    gates = []
    timings = []
    src = metric_stereo.StereoGuard.update
    from tools.native_joint.motion_scale import MotionScale

    raw = MotionScale.update

    def gate(self, *args):
        t = time.perf_counter_ns()
        ret = raw(self, *args)
        timings.append((time.perf_counter_ns() - t) / 1.0e6)
        gates.append(ret)
        return ret

    def timer(self, *args, **kw):
        start = time.perf_counter_ns()
        q = src(self, *args, **kw)
        durations.append((time.perf_counter_ns() - start) / 1.0e6)
        targets.append(q)
        return q

    def create(*args, **kw):
        s = streaming.PoseStream(*args, **kw)
        s.enable_stereo_guard(cams[n][0], limit=limit)
        return s

    if n in e.routes[:6]:
        b = e.read(n)
        with (
            patch.object(e, "PoseStream", create),
            patch.object(metric_stereo.StereoGuard, "update", timer),
            patch.object(MotionScale, "update", gate),
        ):
            y, _, _ = e.stream(b, "B0")
        ctrl = e.stream(e.read(n), "B0")[0]
    else:
        D, obs = read(n)
        state = metric_stereo.StereoGuard(cams[n][0], limit=limit)
        u = vw.VelocityWindow.advance
        times = a["post"][2::2, 0]

        def step(self, pose, *args, **kw):
            if self.scale_motion is None:
                self.enable_acceleration_gate(0.005)
            i = np.searchsorted(times, pose[0] - 1.0e-7)
            if i < len(times) and abs(times[i] - pose[0]) < 1e-7:
                self.stereo_cue = timer(
                    state,
                    obs[i],
                    D["t"][i * 2 : i * 2 + 3],
                    D["stamps"],
                    D["rates"],
                    D["T"],
                    D["K"],
                )
            return u(self, pose, *args, **kw)

        with (
            patch.object(vw.VelocityWindow, "advance", step),
            patch.object(MotionScale, "update", gate),
        ):
            y = e.window(a, "B0")
        ctrl = e.window(a, "B0")
    np.testing.assert_allclose(targets, expected[: len(targets)], rtol=0.0, atol=1.0e-9)
    e.validate(ctrl, a["live"])
    tag = "extended" + str(int(limit * 100))
    check = np.load("paths/" + n + "-" + tag + ".npz")
    pos, rot = e.validate(y, check["p"])
    np.testing.assert_allclose(gates, check["s"][:, 1], rtol=0.0, atol=1.0e-9)
    r = score(n, a, tag, y)
    ms = np.array(durations)
    ms[-len(timings) :] += timings
    r.update(
        n=len(durations),
        med_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        active_pct=float(np.mean(np.abs(check["s"][:, -1]) > 1.0e-10) * 100),
        maxdist=pos,
        maxrot=rot,
    )
    np.savez_compressed("paths/" + n + "-release-" + tag + ".npz", p=y, targets=targets, ms=ms)
    print(
        n,
        tag,
        *[round(r[key], 4) for key in ("ape", "change", "med_ms", "p95_ms", "active_pct")],
        flush=True,
    )
    return r


if __name__ == "__main__":
    for n in sys.argv[1:] or list(cams):
        save("release-" + n + ".csv", [trial(n, v) for v in (0.10, 0.20)])
