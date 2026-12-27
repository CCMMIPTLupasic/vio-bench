"""Reproduce the two changes separately from the same frozen graph and IMU."""

from published import TiltStream, Anchor, HorizonScale, Rotation
from analyze_run import pairs, align
import numpy as np
import csv, io, zipfile

routes = "m3ed winter summer rosario park garden".split()


def load(n):
    with np.load("cache/" + n + ".npz") as c:
        case = dict(c)
    with zipfile.ZipFile("base.zip") as z:
        with np.load(io.BytesIO(z.read("r3/" + n + ".npz"))) as d:
            case.update(gt=d["gt"], lever=d["lever"])
    return case


def evaluate(a, rows):
    j, i = pairs(rows[:, 0], a["gt"])
    target = a["gt"][i, 1:4]
    pos = rows[j, 1:4] + Rotation.from_quat(rows[j, 4:8]).apply(a["lever"])
    delta = align(pos, target) - target
    error = np.sqrt(np.mean(np.sum(delta**2, axis=1)))
    t = rows[j, 0] - rows[j[0], 0]
    k = t.searchsorted(t + 2)
    s = np.flatnonzero(k < len(t))
    s = s[t[k[s]] - t[s] < 2.30]

    def distance(x):
        return np.linalg.norm(x[k[s]] - x[s], axis=1)

    return error, np.mean(abs(distance(pos) - distance(target))) if len(s) else np.nan


def output(a, tau, smooth=(0.0,)):
    raw = a["raw"]
    tilt = TiltStream(a["stamps"], a["acc"], speed_mps=3.0, reference_tau_s=tau)
    anchor = Anchor()
    model = HorizonScale()
    states = np.ones(len(smooth))
    histories = []
    k = 0
    for t, target in zip(a["at"], a["head"]):
        while k < len(raw) and raw[k, 0] <= t:
            updated = tilt.advance(raw[k])
            if not k % 2:
                native = a["native"][k]
                dt = native[0] - anchor.time
                anchor.update(native, updated)
                gain = model.update(native[0], native[1:4], updated[1:4])
                for i, window in enumerate(smooth):
                    beta = (
                        0.0
                        if window == 0.0 or dt > model.span
                        else np.exp(-dt / window)
                    )
                    states[i] = beta * states[i] + (1.0 - beta) * gain
            k += 1
        pose = anchor.apply(target[None])[0]
        if model.window:
            center = model.window[-1][2]
            shifted = np.tile(pose, (len(states), 1))
            shifted[:, 1:4] = center + states[:, None] * (pose[1:4] - center)
            histories.append(np.vstack([pose, shifted]))
        else:
            histories.append(np.tile(pose, (len(states) + 1, 1)))
    return np.stack(histories, axis=1)


def check():
    table = []
    smooth = (0.0, 1.0, 3.0, 5.0)
    with open("paired_cpu.csv") as f:
        data = {v["ds"]: v for v in csv.DictReader(f)}
    for n in routes:
        a = load(n)
        base, horizon = output(a, None)
        alt = output(a, 15.0, smooth)
        vals = [evaluate(a, p) for p in (base, alt[0], horizon, *alt[1:])]
        expected = [
            float(data[n][c]) for c in ("base", "reference", "horizon", "combined")
        ]
        np.testing.assert_allclose(
            [v[0] for v in vals[:4]], expected, atol=1.0e-6, rtol=0.0
        )
        print(n, *[f"{ape:.5f}/{step:.5f}" for ape, step in vals], flush=True)
        for variant, v in zip(
            [
                "balanced",
                "vertical",
                "scale",
                "combined",
                "smooth1",
                "smooth3",
                "smooth5",
            ],
            vals,
        ):
            table.append([n, variant, *v])
    with open("diagnostics.csv", "w") as f:
        csv.writer(f).writerows([["ds", "variant", "APE", "length_2s_mae"], *table])


if __name__ == "__main__":
    check()
