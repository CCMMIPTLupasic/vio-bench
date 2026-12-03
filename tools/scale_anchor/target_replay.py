"""Score scale donors on a saved as-emitted M3ED gyro_online/heading/ run. Requires only NumPy."""

import argparse
import csv
from pathlib import Path
import numpy as np
from anchor_replay import calibrate_stereo, readanchors, replay, score_matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "heading",
        type=Path,
        help="directory with traj_tum.txt and matched_position_eval.txt",
    )
    parser.add_argument("stereo", help="measured stereo window CSV")
    parser.add_argument("foundation", help="FoundationVIO window CSV")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    t = np.loadtxt(args.heading / "traj_tum.txt", ndmin=2)
    m = np.loadtxt(args.heading / "matched_position_eval.txt", ndmin=2)
    ts, xyz = t[:, 0], t[:, 1:4]
    f = readanchors(args.foundation)
    s = readanchors(args.stereo)
    base, _ = score_matched(m, ts, xyz, xyz)
    print(
        f"baseline {base:.6f} m on {len(m)} GT; historical LK/drop control 10.351381 m on 1191 GT"
    )
    rows = [["control", 0, 0, 0, base]]
    for stride in (1, 3, 5, 10):
        for lag in (0.0, 1.8):
            sk = {round(a.start, 6): a for a in s}
            sparse = [
                sk[round(a.start, 6)] for a in f[::stride] if round(a.start, 6) in sk
            ]
            for name, anchors, delay in [
                ("stereo", sparse, lag),
                ("foundation_archive", f[::stride], lag),
                ("stereo+foundation_archive", calibrate_stereo(s, f, stride, lag), 0.0),
            ]:
                cor, _, audit = replay(ts, xyz, anchors, lag=delay)
                _, val = score_matched(m, ts, xyz, cor)
                rows.append([name, stride, lag, len(audit), val])
    with args.out.open("w") as dst:
        w = csv.writer(dst)
        w.writerow(["source", "stride", "lag_s", "updates", "APE_m"])
        w.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()
