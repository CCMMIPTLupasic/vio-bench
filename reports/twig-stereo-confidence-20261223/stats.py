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


def compare(tag, steps, reference, mode):
    rows = read(tag)

    def data(m):
        return {
            r["route"]: r for r in rows if r["mode"] == m and int(r["steps"]) == steps
        }

    base, trial = data(reference), data(mode)
    assert base.keys() == trial.keys() and len(base) == 6
    assert all(base[n]["observations"] == trial[n]["observations"] for n in base)
    delta = np.array(
        [
            [
                100 * (float(trial[n][c]) / float(base[n][c]) - 1)
                for c in ("ape", "scale2", "p95", "rpe")
            ]
            for n in base
        ]
    )
    a, s, p, r = delta.T
    result = dict(
        tag=tag,
        steps=steps,
        reference=reference,
        mode=mode,
        ape=a.mean(),
        median=np.median(a),
        scale=s.mean(),
        p95=p.mean(),
        rpe=r.mean(),
        wins=int((a < 0).sum()),
        scale_wins=int((s < 0).sum()),
    )
    print(
        tag,
        steps,
        reference,
        mode,
        "APE",
        a.round(2),
        "scale",
        s.round(2),
        "mean",
        np.round(list(result.values())[4:], 2),
    )
    return result


if __name__ == "__main__":
    out = []
    for tag in ("screen", "fresh"):
        if not Path(tag + ".csv").exists():
            continue
        for steps in [2] if tag == "screen" else [2, 8]:
            for ref, mode in [
                ("base", "early_stereo"),
                ("base", "quarter"),
                ("early_stereo", "quarter"),
            ]:
                out.append(compare(tag, steps, ref, mode))
    for mode in ("snr", "reverse", "shuffle"):
        out.append(compare("screen", 2, "early_stereo", mode))
    save("relative", out)
