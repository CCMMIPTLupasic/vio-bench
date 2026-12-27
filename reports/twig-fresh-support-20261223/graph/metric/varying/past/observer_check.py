"""Reproduce the recorded Observer output from truncated graph packets without reference data."""

import os, sys, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
src = HERE.parents[4] / "twig-structure-20261223" / "observer"
sys.path.insert(0, str(src))
import replay as obs


def run(k):
    with np.load(src / "data/m3ed.npz") as z:
        a = {f: z[f] for f in ("T", "K")}
        a.update({key: z["main_" + key][:k] for key in ("head", "at")})
        cutoff = a["head"][-1, 0]
        assert np.all(a["at"] <= a["head"][:, 0])
        for key in ("rates", "stamps", "acc"):
            a[key] = z[key][z["stamps"] <= cutoff]
        n = z["main_native"][:, 0].searchsorted(a["at"][-1], side="right")
        for key in ("native", "projected"):
            a[key] = z["main_" + key][:n]
        a["edges"] = z["main_edges"][z["main_edges"][:, 0] < n]
        a["pairs"] = z["main_pairs"][: int(a["edges"][-1, 1])]
        a["obs"] = {
            key: z["obs"][l:r].astype(float)
            for key, l, r in zip(z["keys"], z["cuts"][:-1], z["cuts"][1:])
            if key + 2 < n
        }
    assert "gt" not in a and "live" not in a
    obs.cv2.setRNGSeed(0)
    tuning = obs.streaming.StreamTuning(
        **obs.run_online.stream_tuning("balanced-observer")
    )
    stream = obs.streaming.PoseStream(
        a["T"], a["K"], a["stamps"], a["rates"], a["acc"], tuning=tuning
    )
    updates = {}
    for end, m in a["edges"][tuning.bias_warmup - 1 :: 10]:
        if m >= 10:
            b = a["pairs"][:m]
            updates[a["native"][end, 0]] = obs.motion_bias.fit_bias(b[:, 0], b[:, 1:])
    stream.course._observe = lambda native, image: updates.get(native[0])
    y = []
    for i, x in enumerate(a["native"]):
        if i == 1:
            stream.joint.variant = "base"
        y.extend(stream.push(x, a["projected"][i], None, lambda: a["obs"][i - 2]))
    p = obs.publish(a, np.array(y))
    expected = np.load(HERE.parent / "inputs/twig.npz")["live"][:k]
    diff = abs(p - expected)
    print(k, n, len(y), diff.max(), flush=True)
    np.testing.assert_allclose(p, expected, rtol=0, atol=1.0e-6)
    return dict(
        published=k,
        graph_poses=n,
        max_abs=diff.max(),
        cutoff=cutoff,
        anchor=a["at"][-1],
    )


if __name__ == "__main__":
    rows = [run(k) for k in (249, 497, 742, 993)]
    with open(HERE / "observer_check.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
