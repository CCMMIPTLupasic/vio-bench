"""Re-score the GPU interventions against previous online Balanced cases."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "vio-track-influence"))
from tools.track_influence.paired import CASES
from tools.track_influence.study import write_csv
from tools.track_influence.trajectories import angle_error, errors, matches


def intervals(p, gt, lever, seconds=2):
    # Same non-overlapping interval construction as the first audit.
    j, i = matches(p[:, 0], gt[:, 0])
    x = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(lever)
    t, y = gt[i, 0], gt[i, 1:4]
    k = 0
    values = []
    while k + 1 < len(t) and t[-1] - t[k] >= seconds - 0.3:
        nxt = int(np.argmin(abs(t - t[k] - seconds)))
        if nxt > k and abs(t[nxt] - t[k] - seconds) < 0.3:
            values.append(
                [
                    t[k],
                    t[nxt],
                    abs(np.linalg.norm(x[nxt] - x[k]) - np.linalg.norm(y[nxt] - y[k])),
                ]
            )
            k = nxt
        else:
            k += 1
    return np.array(values)


def paired(a, b):
    np.testing.assert_array_equal(a[:, :2], b[:, :2])
    d = (b[:, 2] - a[:, 2]) * 1000
    # Non-overlapping windows are still dependent. Resample consecutive ~10s blocks.
    key = ((a[:, 0] - a[0, 0]) / 10).astype(int)
    sets = [np.flatnonzero(key == i) for i in np.unique(key)]
    rng = np.random.default_rng(20261215)
    sums = np.array([d[g].sum() for g in sets])
    lengths = np.array([len(g) for g in sets])
    ids = rng.integers(len(sets), size=(4000, len(sets)))
    boots = sums[ids].sum(1) / lengths[ids].sum(1)
    return dict(
        n=len(d),
        blocks=len(sets),
        delta_mm=float(d.mean()),
        wins=int((d < 0).sum()),
        ci95_mm=np.percentile(boots, [2.5, 97.5]).tolist(),
    )


def audit(source, complete=True):
    rows = []
    probes = {}
    borrow = {}
    support = {}
    windows = {}
    failed = []
    cfgs = {}
    tasks = set()
    for path in [here.parent / "measurements.zip", source]:
        with zipfile.ZipFile(path) as z:
            assert not z.testzip()
            for item in sorted(z.namelist()):
                if not item.endswith("/state.json"):
                    continue
                meta = json.loads(z.read(item))
                ds = meta["ds"]
                mode = meta["variant"]
                if path != source and mode not in ("groups", "full"):
                    continue
                if meta["status"] != "done":
                    failed.append(meta["name"])
                    continue
                folder = item[: -len("state.json")]
                protocol = json.loads(z.read(folder + "protocol.json"))
                assert cfgs.setdefault(ds, protocol["config"]) == protocol["config"]
                job = json.loads(z.read(folder + "result.json"))
                if path == source:
                    with zipfile.ZipFile(here / (item.split("/")[0] + ".zip")) as code:
                        assert (
                            hashlib.sha256(code.read("hook.py")).hexdigest()
                            == protocol["hook"]
                        )
                assert meta["task"] not in tasks
                tasks.add(meta["task"])
                profile = job["profile"]
                summary = job["summary"]
                assert (
                    summary["ablation"] == mode
                    and summary["packet_motion"]["packets"] > 0
                )
                assert profile["stereo_calls"] >= meta["n"]
                assert profile["parameters"]["window"] == 10
                p = np.loadtxt(io.BytesIO(z.read(folder + "live.txt")))
                a = np.load(io.BytesIO(z.read(folder + "arrival.npy")))
                assert p.shape == (meta["poses"], 10) and a.shape == (meta["n"], 4)
                assert np.isfinite(p).all() and (np.diff(p[:, 0]) > 0).all()
                np.testing.assert_array_equal(support.setdefault(ds, p[:, 0]), p[:, 0])
                np.testing.assert_allclose(p[:, 0], a[-len(p) :, 0], atol=2e-6, rtol=0)
                assert (
                    (p[:, 8] >= np.arange(len(a) - len(p), len(a))) & (p[:, 8] < len(a))
                ).all()
                with np.load(
                    here.parents[2] / "vio-window-study-20261212" / (ds + ".npz")
                ) as ref:
                    gt, lever = ref["gt"], ref["lever"]
                vals = errors(p, gt, lever)
                assert (
                    abs(vals["ape_m"] - meta["APE"]) < 1e-7
                    and vals["matches"] == meta["matches"]
                )
                assert (ds, mode) not in windows
                windows[ds, mode] = {
                    sec: intervals(p, gt, lever, sec) for sec in (2, 5, 10)
                }
                w = windows[ds, mode][2]
                assert len(w) == vals["intervals"] and np.isclose(
                    np.median(w[:, 2]), vals["median_step_length_error_m"]
                )
                if mode == "probe":
                    probes[ds] = summary["spread_probe"]
                    assert probes[ds]["sampled_steps"] >= 40
                if mode.endswith("fresh"):
                    assert summary["borrow"]["used"] > 0
                    borrow[ds + "_" + mode] = dict(
                        **summary["borrow"],
                        steps=summary["steps"],
                        packet_motion=summary["packet_motion"],
                    )
                if mode == "pooled":
                    # The historic summary only retains the last solve. Its count can be zero.
                    assert (
                        0 <= summary["pooled_rows_below_095"] <= summary["unique_rows"]
                    )
                    assert np.max(np.abs(w[:, 2] - windows[ds, "full"][2][:, 2])) > 1e-5
                rows.append(
                    dict(
                        ds=ds,
                        variant=mode,
                        **vals,
                        mean_length_error_2s_m=float(np.mean(w[:, 2])),
                        relative_rot_deg=angle_error(p, gt) if ds == "m3ed" else None,
                        poses=len(p),
                        fps=meta["fps"],
                        peak=meta["peak"],
                        task=meta["task"],
                    )
                )
    if complete:
        assert len(rows) == 24
        for ds in ("m3ed", "rosario"):
            # Counts accumulate across calls, not distinct tracks. The two
            # solvers can perform different numbers of updates on identical packets.
            a, b = borrow[ds + "_fresh"], borrow[ds + "_placebofresh"]
            assert a["packet_motion"] == b["packet_motion"]
            assert all(0 < rec["used"] <= rec["eligible"] for rec in (a, b))
            print("accumulated calls", ds, a, b)
    ape = {(r["ds"], r["variant"]): r["ape_m"] for r in rows}
    pairs = {}
    for ds in CASES:
        pairs[ds] = {}
        for m0, m1 in [
            ("groups", "full"),
            ("full", "probe"),
            ("full", "shuffle"),
            ("full", "amplified"),
            ("full", "pooled"),
            ("full", "fresh"),
            ("placebofresh", "fresh"),
        ]:
            if (ds, m1) not in windows or (ds, m0) not in windows:
                continue
            val = dict(ape_delta_mm=1000 * (ape[ds, m1] - ape[ds, m0]))
            for sec in [2, 5, 10]:
                val[str(sec)] = paired(windows[ds, m0][sec], windows[ds, m1][sec])
            pairs[ds][m1 + "-" + m0] = val
            print(
                ds,
                m1,
                m0,
                round(val["ape_delta_mm"], 3),
                round(val["2"]["delta_mm"], 3),
                np.round(val["2"]["ci95_mm"], 3),
            )
    write_csv(here / "usage.csv", rows)
    (here / "usage.json").write_text(
        json.dumps(
            dict(
                records=rows,
                comparisons=pairs,
                probe=probes,
                borrow=borrow,
                failed=failed,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    audit(
        here / sys.argv[1] if len(sys.argv) > 1 else here / "measured.zip",
        len(sys.argv) == 1,
    )
