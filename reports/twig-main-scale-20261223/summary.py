import csv
import numpy as np
from pathlib import Path


def read(name):
    with open(name + ".csv") as stream:
        return list(csv.DictReader(stream))


def compare(rows, key, base, trial):
    first = {r[key]: r for r in rows if r["mode"] == base}
    second = {r[key]: r for r in rows if r["mode"] == trial}
    assert first.keys() == second.keys() and first
    return [(n, first[n], second[n]) for n in first]


def main():
    out = []
    for group in ("observer", "graph"):
        for steps in [None] if group == "observer" else [2, 8]:
            rows = [
                r for r in read(group) if steps is None or int(r["iterations"]) == steps
            ]
            for trial in (
                ["cal", "raw"]
                if group == "observer"
                else ["base+cal", "quarter", "quarter+cal"]
            ):
                for n, b, v in compare(
                    rows, "route" if group == "observer" else "name", "base", trial
                ):
                    a, z = float(b["ape"]), float(v["ape"])
                    k = "scale10" if group == "observer" else "scale"
                    assert (
                        b["sha"] == v["sha"]
                        if group == "observer"
                        else b["obs"] == v["obs"]
                    )
                    out.append(
                        dict(
                            group=group,
                            name=n,
                            steps=steps,
                            trial=trial,
                            ape_base=a,
                            ape_new=z,
                            change=100 * (z / a - 1),
                            scale_base=b[k],
                            scale_new=v[k],
                        )
                    )
    with open("summary.csv", "w") as stream:
        writer = csv.DictWriter(stream, out[0])
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        if r["trial"] in ("cal", "base+cal"):
            print(
                r["name"],
                r["steps"],
                np.round(
                    [
                        float(r[k])
                        for k in (
                            "ape_base",
                            "ape_new",
                            "change",
                            "scale_base",
                            "scale_new",
                        )
                    ],
                    5,
                ),
            )


if __name__ == "__main__":
    main()
