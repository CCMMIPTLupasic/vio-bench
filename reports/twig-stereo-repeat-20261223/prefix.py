"""Reproduce the recorded Observer output from truncated graph packets without reference data."""

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
src = HERE
from signals import integrate, Rotation, estimate

import replay as obs
import past
from repeat import packet, NAMES


def run(k, mode):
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
        keys = z["keys"]
        cuts = z["cuts"]
        raw = z["obs"]
        end = cuts[(keys + 2 < n).sum()]
        o = raw[:end].astype(float)
        starts = np.repeat(keys, np.diff(cuts))[:end]
        t = a["native"][:, 0]
        st = a["stamps"]
        ok = (t[starts] >= st[0]) & (t[starts + 2] <= st[-1] + 0.04)
        base = starts[ok].min()
        rot = integrate(
            t[base : starts[ok].max() + 3], st, a["rates"]
        ) * Rotation.from_matrix(a["T"][:3, :3])
        sig = np.zeros((len(o), 6), np.float32)
        sig[ok] = estimate(
            o[ok],
            starts[ok] + o[ok, 0].astype(int) - base,
            starts[ok] + o[ok, 1].astype(int) - base,
            a["K"],
            rot,
            (640, 400),
        )
        with np.load("data/stereo.npz") as stereo:
            dt = stereo["target"][:end]
            fb = float(stereo["fb"])
        if "symmetric" in mode:
            from symmetric import calculate

            delta = calculate(
                a["head"][:, 0],
                st,
                a["rates"],
                a["T"],
                a["K"],
                o,
                starts + o[:, 0].astype(int),
                n,
                "symmetric",
            )
        elif "past" in mode:
            delta = past.build("m3ed", (n, end))
        else:
            delta = np.zeros((len(o), len(NAMES)))
            for key, l, r in zip(keys, cuts[:-1], cuts[1:]):
                if key >= base and key + 2 < n and l < r:
                    delta[l:r] = packet(
                        o[l:r], dt[l:r], fb, a["K"], rot[key - base : key - base + 3]
                    )
        a["obs"] = {
            key: np.c_[o[l:r], sig[l:r], np.full(r - l, 0.5 / fb), delta[l:r] / fb]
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
            with np.load("models/m3ed.npz") as tab:
                assert "m3ed" not in tab["train"]
                stream.joint.likelihood = (
                    "pair_cross",
                    tab["centre"],
                    np.load("models/m3ed-var.npy"),
                )
            stream.joint.policy = "neutral" if "neutral" in mode else "update"
            stream.joint.channel = 14 + NAMES.index(mode.split("_")[-1])
        y.extend(stream.push(x, a["projected"][i], None, lambda: a["obs"][i - 2]))
    p = obs.publish(a, np.array(y))
    expected = np.load(HERE / f"ct/m3ed-{mode}.npz")["path"][:k]
    diff = abs(p - expected)
    print(k, n, len(y), diff.max(), flush=True)
    np.testing.assert_allclose(p, expected, rtol=0, atol=1.0e-6)
    return dict(
        mode=mode,
        published=k,
        graph_poses=n,
        max_abs=diff.max(),
        cutoff=cutoff,
        anchor=a["at"][-1],
    )


if __name__ == "__main__":
    tasks = [
        (k, mode)
        for mode in (
            "pair_cross_point",
            "pair_cross_past_joint",
            "pair_cross_symmetric_point",
            "pair_cross_neutral_past_point",
        )
        for k in (249, 497, 742, 993)
    ]
    from multiprocessing import Pool

    with Pool(3) as pool:
        rows = pool.starmap(run, tasks, chunksize=1)
    with open(HERE / "observer_check.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
