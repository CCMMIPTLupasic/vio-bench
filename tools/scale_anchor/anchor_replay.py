"""Apply completed metric translation windows to future translation increments.

Input trajectory in TUM format. Anchor CSV columns start_s,end_s,metric_chord_m
(optional available_s). An input source and reference must measure the same body
origin. For offline exports, access time is a simulation assumption.
"""

import argparse
import csv
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Anchor:
    start: float
    end: float
    metres: float
    available: float


def interpolate(ts, p, t):
    return np.column_stack([np.interp(t, ts, p[:, i]) for i in range(3)])


def replay(
    ts,
    xyz,
    anchors,
    stride=1,
    lag=0.0,
    alpha=0.5,
    *,
    center_reference=False,
    min_chord_m=1.0,
):
    ts = np.asarray(ts)
    xyz = np.asarray(xyz, dtype=float)
    if (
        len(ts) < 2
        or xyz.shape != (len(ts), 3)
        or not np.isfinite(xyz).all()
        or not np.all(np.isfinite(ts))
        or not np.all(np.diff(ts) > 0)
    ):
        raise ValueError("Expected finite, ascending positions")
    if (
        stride < 1
        or lag < 0
        or not 0 < alpha <= 1
        or not np.isfinite(min_chord_m)
        or min_chord_m <= 0
    ):
        raise ValueError("Invalid filter settings")
    selected = list(anchors)[::stride]
    for a in selected:
        if (
            not np.all(np.isfinite([a.start, a.end, a.metres, a.available]))
            or not a.start < a.end <= a.available
            or a.metres < 0
        ):
            raise ValueError("Invalid anchor time or distance")
    ref_ts, ref_xyz = ts, xyz
    if center_reference:
        # A local symmetric average cancels alternating pose offsets. The time
        # weights preserve affine motion even when frame intervals differ.
        w = ((ts[1:-1] - ts[:-2]) / (ts[2:] - ts[:-2]))[:, None]
        ref_xyz = 0.5 * (xyz[1:-1] + xyz[:-2] + w * (xyz[2:] - xyz[:-2]))
        ref_ts = ts[1:-1]
    pending = []
    for a in selected:
        ready = a.available + lag
        if center_reference:
            if len(ref_ts) < 2 or a.start < ref_ts[0] or a.end > ref_ts[-1]:
                continue
            right = np.searchsorted(ts, a.end)
            ready = max(ready, ts[right + 1])
        pending.append((ready, a))
    pending.sort(key=lambda pair: pair[0])
    out = xyz.copy()
    gains = np.ones(len(ts) - 1)
    log_gain = 0.0
    cursor = 0
    audit = []
    for k, t in enumerate(ts[:-1]):
        while cursor < len(pending) and pending[cursor][0] <= t + 1e-10:
            _, a = pending[cursor]
            cursor += 1
            if a.start < ts[0] or a.end > t + 1e-10:
                continue
            # Restrict interpolation explicitly to positions already observed.
            nref = k - 1 if center_reference else k + 1
            endpoints = interpolate(ref_ts[:nref], ref_xyz[:nref], [a.start, a.end])
            own = np.linalg.norm(endpoints[1] - endpoints[0])
            if min(own, a.metres) < min_chord_m:
                continue
            proposal = a.metres / own
            log_gain = (1 - alpha) * log_gain + alpha * np.log(
                np.clip(proposal, 0.8, 1.25)
            )
            audit.append((t, a.start, a.end, own, a.metres, proposal, np.exp(log_gain)))
        gains[k] = np.exp(log_gain)
        out[k + 1] = out[k] + gains[k] * (xyz[k + 1] - xyz[k])
    return out, gains, audit


def calibrate_stereo(cheap, heavy, stride=5, lag=0.0, alpha=0.5):
    """Use occasional heavy windows to calibrate the cheap stereo length source.

    The output follows the cheap source cadence. Each emitted window uses only
    pairs whose two measurements were already available at that instant.
    """
    if stride < 1 or lag < 0 or not 0 < alpha <= 1:
        raise ValueError("Invalid calibration settings")
    cheap = sorted(cheap, key=lambda a: a.available)

    def interval(a):
        return round(a.start, 6), round(a.end, 6)

    indexed = {interval(a): a for a in cheap}
    events = []
    for a in list(heavy)[::stride]:
        c = indexed.get(interval(a))
        if c and min(c.metres, a.metres) >= 1:
            events.append((max(c.available, a.available + lag), a.metres / c.metres))
    events.sort()
    offset = 0.0
    cursor = 0
    out = []
    for c in cheap:
        while cursor < len(events) and events[cursor][0] <= c.available:
            offset = (1 - alpha) * offset + alpha * np.log(
                np.clip(events[cursor][1], 0.8, 1.25)
            )
            cursor += 1
        out.append(Anchor(c.start, c.end, c.metres * np.exp(offset), c.available))
    return out


def rigid_rmse(est, gt, scale=1.0):
    if est.shape != gt.shape or len(est) < 3:
        raise ValueError("Need matched 3D positions")
    x = est - est.mean(0)
    y = gt - gt.mean(0)
    U, _, Vt = np.linalg.svd(x.T @ y)
    D = np.eye(3)
    D[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    aligned = scale * x @ (U @ D @ Vt) + gt.mean(0)
    return np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1)))


def readanchors(path, *, charge_cpu=False):
    with open(path) as f:
        return [
            Anchor(
                float(r["start_s"]),
                float(r["end_s"]),
                float(r["metric_chord_m"]),
                float(r.get("available_s") or r["end_s"])
                + (float(r["cpu_wall_s"]) if charge_cpu else 0.0),
            )
            for r in csv.DictReader(f)
        ]


def score_matched(m, ts, xyz, out):
    if m.shape[1] < 7:
        raise ValueError("Expected matched timestamp, estimate XYZ and reference XYZ")
    t = m[:, 0]
    if t.min() < ts[0] or t.max() > ts[-1]:
        raise ValueError("Matched timestamps outside trajectory")
    orig = interpolate(ts, xyz, t)
    corr = interpolate(ts, out, t)
    # Some archival files contain aligned estimates. Recover their fixed
    # rigid frame and preserve the archived association and position residuals.
    x = orig - orig.mean(0)
    y = m[:, 1:4] - m[:, 1:4].mean(0)
    u, _, v = np.linalg.svd(x.T @ y)
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ v))
    rot = u @ d @ v
    residual = np.sqrt(np.mean(np.sum((x @ rot - y) ** 2, axis=1)))
    if residual > 0.01:
        raise ValueError(
            f"Timestamp/association mismatch, RMS {residual:.3f} m; use the original evaluator"
        )
    gt = m[:, 4:7]
    raw = m[:, 1:4]
    adjusted = raw + (corr - orig) @ rot
    return rigid_rmse(raw, gt), rigid_rmse(adjusted, gt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trajectory")
    ap.add_argument("anchors")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--lag", type=float, default=0.0)
    ap.add_argument(
        "--matched",
        help="Archived matched evaluation: timestamp, estimate xyz, GT xyz in common frame. Verify baseline before comparing.",
    )
    ap.add_argument(
        "--stereo",
        help="Cheap stereo window CSV. Use primary anchor CSV periodically to calibrate these lengths.",
    )
    ap.add_argument(
        "--center-reference",
        action="store_true",
        help="Use centered three-pose endpoints once the next frame arrives.",
    )
    ap.add_argument(
        "--charge-cpu",
        action="store_true",
        help="Add measured cpu_wall_s to each input stereo window delivery time.",
    )
    args = ap.parse_args()
    a = np.loadtxt(args.trajectory, ndmin=2)
    anchors = readanchors(args.anchors, charge_cpu=args.charge_cpu and not args.stereo)
    if args.stereo:
        anchors = calibrate_stereo(
            readanchors(args.stereo, charge_cpu=args.charge_cpu),
            anchors,
            args.stride,
            args.lag,
        )
        out, gains, audit = replay(
            a[:, 0], a[:, 1:4], anchors, center_reference=args.center_reference
        )
    else:
        out, gains, audit = replay(
            a[:, 0],
            a[:, 1:4],
            anchors,
            args.stride,
            args.lag,
            center_reference=args.center_reference,
        )
    corrected = a.copy()
    corrected[:, 1:4] = out
    np.savetxt(args.out, corrected, fmt="%.10f")
    print("applied updates", len(audit), "gain range", gains.min(), gains.max())
    if args.matched:
        m = np.loadtxt(args.matched, ndmin=2)
        baseline, updated = score_matched(m, a[:, 0], a[:, 1:4], out)
        print("common positions", len(m), "SE3 baseline / corrected", baseline, updated)


if __name__ == "__main__":
    main()
