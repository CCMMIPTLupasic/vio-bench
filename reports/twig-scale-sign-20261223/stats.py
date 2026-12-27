import csv
from pathlib import Path

import numpy as np


def read(name):
    with open(name + ".csv") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with open(name + ".csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(tag, steps, base, mode):
    rows = read(tag) + (read("combo") if tag == "dev" else [])
    ix = {(r["route"], r["mode"]): r for r in rows if int(r["steps"]) == steps}
    names = [n for n, m in ix if m == base]
    detail = []
    for n in names:
        b = ix[n, base]
        r = ix[n, mode]
        assert b["observations"] == r["observations"]
        delta = {
            k: 100 * (float(r[k]) / float(b[k]) - 1)
            for k in ("ape", "scale2", "p95", "rpe")
        }
        s, t = map(float, (b["signed2"], r["signed2"]))
        obs = np.load(
            "measurements/" + n + ("_raw.npy" if mode.endswith("raw") else "_cal.npy")
        )
        p = np.load(f"paths/{n}_{base}_{steps}.npy")
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        valid = (d > 1.0e-6) & (obs[:, 1] > 0.0)
        gain = np.median(obs[valid, 0] / d[valid] - 1) * 100
        detail.append(
            dict(
                tag=tag,
                steps=steps,
                baseline=base,
                mode=mode,
                route=n,
                **delta,
                signed_before=s,
                signed_after=t,
                gain=gain,
                direction_ok=int((t - s) * s < 0),
                gain_ok=int(s * gain < 0),
            )
        )

    def values(k):
        return np.array([r[k] for r in detail])

    summary = dict(
        tag=tag,
        steps=steps,
        baseline=base,
        mode=mode,
        n=len(names),
        wins=int(sum(values("ape") < 0)),
        scale_wins=int(sum(values("scale2") < 0)),
        median=np.median(values("ape")),
        **{k: values(k).mean() for k in ("ape", "scale2", "rpe", "p95")},
        sign=sum(values("direction_ok")),
        gain_ok=sum(values("gain_ok")),
    )
    print(tag, steps, base, mode, np.round(list(summary.values())[4:], 2))
    return detail, summary


if __name__ == "__main__":
    rows, summary = [], []
    for tag in ("dev", "test"):
        if not Path(tag + ".csv").exists():
            continue
        for steps in [2] if tag == "dev" else [2, 8]:
            for b, m in [
                ("base", "base+raw"),
                ("base", "base+cal"),
                ("base", "quarter"),
                ("base", "quarter+cal"),
                ("quarter", "quarter+cal"),
                ("quarter", "base+cal"),
            ]:
                d, s = compare(tag, steps, b, m)
                rows.extend(d)
                summary.append(s)
    save("relative", rows)
    save("summary", summary)
