"""Cross-check paired pose clocks, APE, baseline configuration and the online anchor timestamps."""

import sys, hashlib, io, json, csv, zipfile
import numpy as np
from analyze_run import metrics, align, pairs
from scipy.spatial.transform import Rotation


def read(z, f):
    return np.loadtxt(io.BytesIO(z.read(f)))


def get(z, d, p):
    a = metrics(z, p + "state.json")
    q = read(z, p + "live.txt")
    g = np.load(io.BytesIO(z.read(p.split("/")[0] + "/" + d + ".npz")))
    gt = g["gt"]
    j, i = pairs(q[:, 0], gt)
    pos = q[j, 1:4] + Rotation.from_quat(q[j, 4:8]).apply(g["lever"])
    error = np.linalg.norm(align(pos, gt[i, 1:4]) - gt[i, 1:4], axis=1)
    ix = (q[j, 0] - q[j[0], 0]).searchsorted(q[j, 0] - q[j[0], 0] + 2)
    s = np.flatnonzero(ix < len(i))
    u = ix[s]
    ok = (q[j[u], 0] - q[j[s], 0]) < 2.30
    s, u = s[ok], u[ok]
    diff = abs(
        np.linalg.norm(pos[u] - pos[s], axis=1)
        - np.linalg.norm(gt[i[u], 1:4] - gt[i[s], 1:4], axis=1)
    )
    P = align(pos, gt[i, 1:4])
    v = P[u] - P[s]
    w = gt[i[u], 1:4] - gt[i[s], 1:4]
    valid = np.linalg.norm(w, axis=1) > 0.50
    angle = np.degrees(
        np.arctan2(np.linalg.norm(np.cross(v, w), axis=1), np.sum(v * w, axis=1))
    )
    angle[np.linalg.norm(v, axis=1) < 1.0e-7] = 180.0
    a.update(
        angle_n=int(valid.sum()),
        direction_median=float(np.median(angle[valid])),
        direction_p90=float(np.percentile(angle[valid], 90)),
        vector_mae=float(np.linalg.norm(v - w, axis=1).mean()),
    )
    a.update(
        matches=len(j),
        max_position_m=float(error.max()),
        length_2s_mae=float(np.mean(diff)),
    )
    return a, q, gt, g["lever"], np.c_[q[j, 0] - q[j[0], 0], error]


def audit(path):
    rows = []
    traces = {}
    with zipfile.ZipFile("base.zip") as base, zipfile.ZipFile(path) as z:
        assert base.testzip() is None and z.testzip() is None
        for file in sorted(z.namelist()):
            if not file.endswith("/state.json"):
                continue
            log = json.loads(z.read(file))
            if log["status"] != "done":
                continue
            d = log["ds"]
            p = file[: -len("state.json")]
            key = p.split("/")[0]
            proto = json.loads(z.read(p + "protocol.json"))
            baseline = "r3/" + d + "-full/"
            cfg = json.loads(base.read(baseline + "protocol.json"))
            assert proto["config"] == cfg["config"], d

            def argv(record):
                cmd = record["job"]["argv"].copy()
                cmd[1] = "start.py"
                cmd[cmd.index("--out") + 1] = "OUTPUT"
                return cmd

            assert argv(proto) == argv(cfg), d
            with zipfile.ZipFile(key + ".zip") as code:
                assert z.read(key + "/jobs.json") == code.read("jobs.json")
                for k, v in proto["plumbing"].items():
                    assert hashlib.sha256(code.read(k)).hexdigest() == v
            a, q, gt, lever, trace = get(z, d, p)
            b, u, ref, arm, tref = get(base, d, baseline)
            np.testing.assert_array_equal(gt, ref)
            np.testing.assert_array_equal(lever, arm)
            np.testing.assert_array_equal(q[:, [0, 8]], u[:, [0, 8]])
            profile = json.loads(z.read(p + "result.json"))["profile"]
            old_profile = json.loads(base.read(baseline + "result.json"))["profile"]
            assert profile["parameters"] == old_profile["parameters"]
            assert profile["anchor_lag"] == old_profile["anchor_lag"] == 14
            assert not profile["paced"] and not old_profile["paced"]
            clock = np.load(io.BytesIO(z.read(p + "arrival.npy")))[:, 0]
            prev = np.load(io.BytesIO(base.read(baseline + "arrival.npy")))[:, 0]
            np.testing.assert_array_equal(clock, prev)
            assert len(clock) == log["n"] and np.all(np.diff(clock) > 0.0)
            np.testing.assert_allclose(
                clock[-len(q) :], q[:, 0], rtol=0.0, atol=0.000001
            )
            assert len(clock) - len(q) == (34 if d == "m3ed" else 0)
            assert profile["stereo_calls"] >= len(clock)
            assert np.all(q[:, 8] >= np.arange(len(clock) - len(q), len(clock)))
            assert np.all(q[:, 8] < len(clock))
            g = read(z, p + "anchor.txt")
            assert np.all(np.isfinite(g)) and g.shape[1] == 3
            assert np.all(np.diff(g[:, 0]) > 0) and np.all(g[:, 1] > 0.0)
            np.testing.assert_allclose(
                q[::2, 0][: len(g)], g[:, 0], rtol=0.0, atol=0.000001
            )
            np.testing.assert_array_equal(trace[:, 0], tref[:, 0])
            with open("paired_cpu.csv") as stream:
                cpu = next(r for r in csv.DictReader(stream) if r["ds"] == d)
            a.update(
                base=b["APE"],
                baseline_task=b["task"],
                base_fps=b["fps"],
                base_length_2s_mae=b["length_2s_mae"],
                base_direction=b["direction_median"],
                base_direction_p90=b["direction_p90"],
                base_vector_mae=b["vector_mae"],
                base_max=b["max_position_m"],
                gain_mm=(b["APE"] - a["APE"]) * 1000,
                gain_pct=100 * (1 - a["APE"] / b["APE"]),
                poses=len(q),
                anchors=len(g),
                p10=np.quantile(g[:, 1], 0.1),
                p90=np.quantile(g[:, 1], 0.9),
                frames=len(clock),
                required_hz=(len(clock) - 1) / (clock[-1] - clock[0]),
                wall_fps=len(clock) / log["wall_s"],
                cpu_ape=float(cpu["combined"]),
                base_cpu=float(cpu["base"]),
            )
            rows.append(a)
            traces[d + "_base"] = tref
            traces[d + "_" + a["variant"]] = trace
            print(
                d,
                a["variant"],
                *[
                    round(a[k], 5)
                    for k in [
                        "base",
                        "APE",
                        "gain_mm",
                        "base_length_2s_mae",
                        "length_2s_mae",
                        "gain_pct",
                        "required_hz",
                        "fps",
                    ]
                ],
            )
    if not rows:
        return
    assert len({(a["ds"], a["variant"]) for a in rows}) == len(rows)
    with open("comparison.csv", "w") as stream:
        w = csv.DictWriter(stream, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed("errors.npz", **traces)


if __name__ == "__main__":
    audit(sys.argv[1])
