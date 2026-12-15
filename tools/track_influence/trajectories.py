"""Independent audit of complete trajectory jobs including support and triggers."""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .study import write_csv


def matches(t, ref):
    pairs = {}
    for i, stamp in enumerate(ref):
        j = int(np.argmin(abs(t - stamp)))
        dt = abs(t[j] - stamp)
        if dt < 0.08 and (j not in pairs or (dt, i) < pairs[j]):
            pairs[j] = (dt, i)
    j = sorted(pairs)
    return np.array(j), np.array([pairs[k][1] for k in j])


def errors(p, gt, lever):
    j, i = matches(p[:, 0], gt[:, 0])
    x = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(lever)
    y = gt[i, 1:4]
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    # Independent proper-rotation Kabsch via SciPy, scale fixed to 1.
    align, _ = Rotation.align_vectors(yc, xc)
    x = align.apply(xc)
    d = np.linalg.norm(x - yc, axis=1)
    t = gt[i, 0]
    # Disjoint ~2s windows. No assumed body attitude in position-only data.
    k, l = [], []
    cur = 0
    while cur + 1 < len(t):
        nxt = int(np.argmin(abs(t - t[cur] - 2)))
        if t[-1] - t[cur] < 1.7:
            break
        if nxt > cur and abs(t[nxt] - t[cur] - 2) < 0.3:
            k.append(cur)
            l.append(nxt)
            cur = nxt
        else:
            cur += 1
    if not k:
        raise ValueError("No displacement support")
    length = np.abs(
        np.linalg.norm(x[l] - x[k], axis=1) - np.linalg.norm(yc[l] - yc[k], axis=1)
    )
    vec = np.linalg.norm((x[l] - x[k]) - (yc[l] - yc[k]), axis=1)
    return {
        "matches": len(i),
        "ape_m": float(np.sqrt(np.mean(d**2))),
        "p95_position_m": float(np.percentile(d, 95)),
        "end_m": float(d[-1]),
        "intervals": len(k),
        "median_step_length_error_m": float(np.median(length)),
        "p95_step_length_error_m": float(np.percentile(length, 95)),
        "p95_aligned_step_vector_error_m": float(np.percentile(vec, 95)),
    }


def angle_error(p, gt):
    # Only M3ED has measured reference orientations. Interpolate at pose times.
    keep = (p[:, 0] >= gt[0, 0]) & (p[:, 0] <= gt[-1, 0])
    p = p[keep]
    g = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(p[:, 0])
    q = Rotation.from_quat(p[:, 4:8])
    k = np.arange(0, len(p), round(2 / np.median(np.diff(p[:, 0]))))
    gst = g[k[:-1]].inv() * g[k[1:]]
    est = q[k[:-1]].inv() * q[k[1:]]
    return float(np.degrees(np.median((gst.inv() * est).magnitude())))


def audit(results, refs, output):
    rows = []
    seen = {}
    support = {}
    changes = {}
    aborted = []
    with zipfile.ZipFile(results) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt results")
        for path in sorted(z.namelist()):
            if not path.endswith("state.json"):
                continue
            base = path[: -len("state.json")]
            meta = json.loads(z.read(path))
            if meta["status"] != "done":
                aborted.append(meta)
                continue
            ds, mode = meta["ds"], meta["variant"]
            if (ds, mode) in seen:
                raise ValueError("Duplicate result")
            seen[ds, mode] = True
            job = json.loads(z.read(base + "result.json"))
            cfg = job["profile"]
            assert job["summary"]["ablation"] == mode.split("_")[0]
            if mode == "ct3":
                assert job["summary"]["packet_motion"]["nonunit"] > 0
            if mode.split("_")[0] not in ("groups", "full", "post"):
                assert not cfg["splits"]
            assert cfg["stereo_calls"] >= meta["n"]
            p = np.loadtxt(io.BytesIO(z.read(base + "live.txt")))
            a = np.load(io.BytesIO(z.read(base + "arrival.npy")))
            assert p.shape == (meta["poses"], 10) and a.shape == (meta["n"], 4)
            assert np.isfinite(p).all() and (np.diff(p[:, 0]) > 0).all()
            assert np.array_equal(support.setdefault(ds, p[:, 0]), p[:, 0])
            assert np.allclose(p[:, 0], a[-len(p) :, 0], atol=2e-6, rtol=0)
            trigger = p[:, 8].astype(int)
            assert np.all(trigger >= np.arange(len(a) - len(p), len(a))) and np.all(
                trigger < len(a)
            )
            with np.load(refs / (ds + ".npz")) as ref:
                gt = ref["gt"]
                lever = ref["lever"]
            vals = errors(p, gt, lever)
            assert (
                abs(vals["ape_m"] - meta["APE"]) < 1e-7
                and vals["matches"] == meta["matches"]
            )
            assert np.isclose(len(a) / (a[-1, 3] - a[0, 2]), meta["fps"])
            if "_" in mode:
                tag = (ds, mode.split("_")[1])
                damage = json.loads(z.read(base + "damage.json"))
                assert damage["regime"] == tag[1] and damage == meta["injection"]
                assert changes.setdefault(tag, damage) == damage
            row = dict(
                ds=ds,
                variant=mode,
                frames=len(a),
                poses=len(p),
                **vals,
                rotation_deg=angle_error(p, gt) if ds == "m3ed" else None,
                fps=meta["fps"],
                required_hz=(len(a) - 1) / (a[-1, 0] - a[0, 0]),
                p95_compute_ms=meta["p95_ms"],
                peak_alloc_mib=meta["peak"],
                peak_reserved_mib=meta["reserve"],
                task=meta["task"],
            )
            rows.append(row)
            print(
                ds,
                mode,
                round(vals["ape_m"], 4),
                round(vals["p95_step_length_error_m"], 3),
                round(row["fps"], 1),
            )
    write_csv(output / "trajectory.csv", rows)
    summary = {
        "completed": len(rows),
        "aborted": aborted,
        "records": rows,
        "perturbations": {k[0] + "_" + k[1]: v for k, v in changes.items()},
    }
    (output / "trajectory.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    return summary


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
