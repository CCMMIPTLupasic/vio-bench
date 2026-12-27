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


def summary():
    base = {(r["route"], r["limit"]): r for r in read("results") if r["frames"] == "0"}
    out = []
    for f in ("results", "selective", "adjacent", "comparison"):
        if not Path(f + ".csv").is_file():
            continue
        obs = read(f)
        for t in ("2", "8", "24", "96"):
            groups = {}
            for r in obs:
                if r["limit"] != t:
                    continue
                b = base[r["route"], t]
                v = [
                    100 * (float(r[k]) / float(b[k]) - 1)
                    for k in ("ape", "scale2", "p95")
                ]
                groups.setdefault(r.get("frames", r.get("rule")), []).append(v)
            for name, d in groups.items():
                a = np.array(d)
                row = dict(
                    mode=name,
                    steps=t,
                    ape=a[:, 0].mean(),
                    median=np.median(a[:, 0]),
                    scale=a[:, 1].mean(),
                    p95=a[:, 2].mean(),
                    wins=sum(a[:, 0] < 0),
                )
                out.append(row)
                if t == "96" or name == "near_half":
                    print(
                        name,
                        t,
                        a[:, 0].round(2),
                        np.round(list(row.values())[2:], 3),
                        a[:, 1].round(2),
                    )
    save("summary", out)


if __name__ == "__main__":
    summary()
