"""Replay synchronized dense stereo and archived FoundationVIO lengths on Rosario."""

import argparse
import csv
import io
import itertools
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml

from anchor_replay import Anchor, calibrate_stereo, interpolate, replay
from score_transfer_stereo import POSES, assess
from transfer_replay import stamp
from transfer_stereo import measure, timestamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "grid", "foundation_zip", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.foundation_zip) as bundle:
        (member,) = [p for p in bundle.namelist() if "01_Archive/04_Rosario" in p]
        batch = list(csv.DictReader(io.StringIO(bundle.read(member).decode())))
    heavy = [
        Anchor(stamp(a), stamp(b), float(a["opt_rel_trans"]), stamp(b))
        for a, b in itertools.pairwise(batch)
    ]
    ns = timestamps(args.grid)
    times = ns.astype(float) * 1e-9
    valid = np.zeros(len(ns) - 1, bool)
    transforms = np.zeros((len(valid), 4, 4))
    cost = np.zeros(len(valid))
    seen = np.zeros(len(valid), bool)

    def observe(i, transform, elapsed, *_):
        seen[i], cost[i] = True, elapsed
        if transform is not None:
            transforms[i], valid[i] = transform, True

    duration = (int(ns[-1]) - int(ns[0])) * 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        measure(
            args.inputs,
            args.grid,
            duration + 10,
            0,
            600,
            Path(tmp) / "path.csv",
            duration,
            observe_step=observe,
        )
    assert seen.all()
    extrinsic = np.array(
        yaml.safe_load((args.inputs / "intrinsics.yaml").read_text())["T_camera_output"]
    )
    cheap = []
    for anchor in heavy:
        if anchor.start < times[0] or anchor.end > times[-1]:
            continue
        i = times.searchsorted(anchor.start, side="right") - 1
        j = times.searchsorted(anchor.end)
        if not valid[i:j].all():
            continue
        pose = np.eye(4)
        positions = [extrinsic[:3, 3]]
        for step in transforms[i:j]:
            pose = pose @ step
            positions.append((pose @ extrinsic)[:3, 3])
        endpoints = interpolate(
            times[i : j + 1], np.array(positions), [anchor.start, anchor.end]
        )
        chord = np.linalg.norm(endpoints[1] - endpoints[0])
        cheap.append(Anchor(anchor.start, anchor.end, chord, times[j] + sum(cost[i:j])))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "rosario-foundation-paired.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["start_s", "end_s", "metric_chord_m", "available_s", "foundation_m"]
        )
        lookup = {a.start: a.metres for a in heavy}
        writer.writerows(
            (a.start, a.end, a.metres, a.available, lookup[a.start]) for a in cheap
        )

    tr = np.loadtxt(POSES / "rosario/traj_tum.txt")
    with (args.out / "rosario-foundation-mix.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["mode", "phase", "updates", "common_GT", "baseline_m", "APE_m"]
        )
        for phase in range(5):
            mixed = calibrate_stereo(cheap, heavy[phase:], 5, 1.8)
            for mode, source, delay in [
                ("dense_stereo", cheap, 0.0),
                ("foundation", heavy[phase::5], 1.8),
                ("mixed", mixed, 0.0),
            ]:
                out, _, history = replay(
                    tr[:, 0], tr[:, 1:4], source, lag=delay, center_reference=True
                )
                base, ape, n = assess("rosario", tr, out)
                writer.writerow([mode, phase, len(history), n, base, ape])


if __name__ == "__main__":
    main()
