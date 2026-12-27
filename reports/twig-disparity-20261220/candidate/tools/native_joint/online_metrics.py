"""Audit a completed online RGB-D replay. Evaluation is separate from inference."""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluation import rigid_errors, sensor_positions


def position_error(trajectory, gt, lever):
    """Match each GT sample to its nearest pose, keeping one GT per pose."""
    positions = sensor_positions(trajectory, lever)
    clock = positions[:, 0]
    gt = np.asarray(gt, float)
    if gt.ndim != 2 or gt.shape[1] < 4 or not np.isfinite(gt[:, :4]).all():
        raise ValueError("Invalid reference positions")
    k = clock.searchsorted(gt[:, 0])
    left, right = np.maximum(0, k-1), np.minimum(k, len(clock)-1)
    closest = np.where(abs(clock[left]-gt[:, 0]) <= abs(clock[right]-gt[:, 0]), left, right)
    pairs = {}
    for i, j in enumerate(closest):
        delta = abs(clock[j]-gt[i, 0])
        if delta < .08 and (j not in pairs or (delta, i) < pairs[j]):
            pairs[j] = delta, i
    ids = sorted(pairs)
    truth = gt[[pairs[j][1] for j in ids], 1:4]
    errors = rigid_errors(positions[ids, 1:4], truth)
    return dict(matched=len(ids), ape_rmse_m=errors["ape_rmse_m"])


def _distribution(values):
    return dict(zip(("p50", "p95", "p99", "max"),
                    np.percentile(values, [50, 95, 99, 100]).tolist()))


def percentiles(seconds):
    if not len(seconds) or not np.isfinite(seconds).all() or np.min(seconds) < -1e-6:
        raise ValueError("Invalid delay")
    return _distribution(1000*seconds)


def _corrections(previous, prediction, final):
    """Local jumps at confirmation, in the output frame. These are not GT errors."""
    from scipy.spatial.transform import Rotation

    def changes(other):
        distance = np.linalg.norm(other[:, 1:4]-final[:, 1:4], axis=1)
        delta = Rotation.from_quat(other[:, 4:8]).inv()*Rotation.from_quat(final[:, 4:8])
        return dict(position_m=_distribution(distance),
                    rotation_deg=_distribution(np.rad2deg(delta.magnitude())))
    return dict(hold=changes(previous), prediction=changes(prediction))


def audit(arrival, poses, *, paced, preview=None, gt=None, lever=None):
    """Times are camera stamp, target arrival, start of processing, GPU handoff."""
    n = len(arrival)
    if (n < 2 or arrival.shape != (n, 4) or not np.isfinite(arrival).all()
            or np.any(np.diff(arrival[:, :3], axis=0) <= 0)
            or np.any(arrival[:, 3] < arrival[:, 2])):
        raise ValueError("Expected strictly ordered, finite arrival data")
    if (not len(poses) or poses.shape != (len(poses), 10) or not np.isfinite(poses).all()
            or len(poses) > n or not np.allclose(poses[:, 0], arrival[-len(poses):, 0],
                                                rtol=0., atol=2.e-6)
            or np.any(np.diff(poses[:, 9]) < 0)):
        raise ValueError("Missing or non-monotone online output")
    trigger = poses[:, 8].astype(int)
    ids = np.arange(n-len(poses), n)
    if (np.any(trigger >= n) or np.any(trigger < ids)
            or not np.array_equal(trigger, poses[:, 8])):
        raise ValueError("Invalid trigger frame")
    required = (n-1)/(arrival[-1, 0]-arrival[0, 0])
    elapsed = max(arrival[-1, 3], poses[-1, 9])-arrival[0, 2]
    result = dict(frames=n, emitted=len(poses), initial_omissions=n-len(poses),
                  input_hz=required, paced=paced, stream_seconds=elapsed,
                  first_result_s=poses[0, 9]-arrival[0, 2],
                  after_trigger_ms=percentiles(poses[:, 9]-arrival[trigger, 2]))
    if gt is not None:
        result.update(position_error(poses[:, :8], gt, lever))
    if not paced:
        if preview is not None:
            raise ValueError("A preview needs real-time input")
        result["stream_fps"] = n/elapsed
        return result
    deadlines = arrival[:, 1]
    result.update(delay_ms=percentiles(poses[:, 9]-deadlines[ids]),
                  queue_ms=percentiles(arrival[:, 2]-deadlines),
                  last_delay_ms=1000*(poses[-1, 9]-deadlines[-1]))
    if preview is None or not len(preview):
        result["preview"] = {"emitted": 0}
        return result
    if preview.shape != (len(preview), 12) or not np.isfinite(preview).all():
        raise ValueError("Invalid preview format")
    frame = preview[:, 8].astype(int)
    source = poses[:, 0].searchsorted(preview[:, 9])
    if (frame[0] < 0 or frame[-1] >= n or np.any(np.diff(frame) <= 0)
            or not np.array_equal(frame, preview[:, 8])
            or not np.array_equal(arrival[frame, 0], preview[:, 0])
            or np.any(source >= len(poses)) or not np.array_equal(poses[source, 0], preview[:, 9])
            or np.any(poses[source, 9] > preview[:, 11]+1.e-6)
            or np.any(preview[:, 10] < deadlines[frame]-1.e-6)
            or np.any(preview[:, 10] > preview[:, 11])
            or np.any(preview[:, 9] >= preview[:, 0])):
        raise ValueError("Preview uses inaccessible or inconsistent poses")
    result["preview"] = dict(emitted=len(frame), first_index=int(frame[0]),
                             gaps_after_first=int(n-frame[0]-len(frame)),
                             horizon_ms=percentiles(preview[:, 0]-preview[:, 9]),
                             delay_ms=percentiles(preview[:, 11]-deadlines[frame]))
    confirmed = poses[frame-ids[0]]
    result["preview"]["corrections"] = _corrections(poses[source], preview, confirmed)
    if gt is not None:
        result["preview"].update(position_error(preview[:, :8], gt, lever))
        held = poses[source, :8].copy()
        held[:, 0] = preview[:, 0]
        result["preview"]["hold"] = position_error(held, gt, lever)
        result["preview"]["confirmed"] = position_error(confirmed[:, :8], gt, lever)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--lever", type=float, nargs=3)
    parser.add_argument("--export-tum", action="store_true")
    args = parser.parse_args()
    if (args.gt is None) != (args.lever is None):
        parser.error("Supply GT and its calibrated lever arm together")
    d = args.out
    meta = json.loads((d/"online.json").read_text())
    inputs = np.load(d/"arrival.npy", allow_pickle=False)
    poses = np.loadtxt(d/"online.txt", ndmin=2)
    f = d/"preview.txt"
    preview = np.loadtxt(f, ndmin=2) if f.is_file() and f.stat().st_size else None
    gt = np.loadtxt(args.gt, ndmin=2) if args.gt else None
    result = audit(inputs, poses, paced=meta["paced"], preview=preview, gt=gt, lever=args.lever)
    if args.export_tum:
        for name, rows in (("online", poses), ("preview", preview)):
            if rows is not None:
                with (d/(name+"_tum.txt")).open("x") as handle:
                    np.savetxt(handle, rows[:, :8], fmt="%.17g")
    print(json.dumps({**meta, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
