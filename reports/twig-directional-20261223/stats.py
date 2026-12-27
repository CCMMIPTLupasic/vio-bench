import csv
import numpy as np


def load(*files):
    rows = []
    for f in files:
        with open(f + ".csv") as stream:
            rows.extend(csv.DictReader(stream))
    return rows


def select(rows, gate=100, steps=24):
    return {
        (r["route"], r["mode"]): r
        for r in rows
        if int(r.get("gate", 100)) == gate
        and int(r.get("steps", 24)) == steps
        and r.get("age", "9") == "9"
    }


def delta(b, m, k="ape"):
    return np.array(
        [
            100 * (float(b[n, m][k]) / float(r[k]) - 1)
            for (n, s), r in b.items()
            if s == "base"
        ]
    )


def summary():
    out = []
    for source, rows, settings in [
        ("Observer", load("observer"), [(100, 24)]),
        (
            "CT3",
            load("clips", "asymmetry", "controls", "sensitivity", "convergence"),
            [(100, 24), (60, 24), (100, 48), (60, 48), (100, 96), (100, 256)],
        ),
    ]:
        for g, t in settings:
            b = select(rows, g, t)
            for m in sorted(set(s for n, s in b) - {"base"}):
                d = delta(b, m)
                assert len(d) == 6
                row = dict(
                    source=source,
                    gate=g if source == "CT3" else "",
                    steps=t if source == "CT3" else "",
                    mode=m,
                    ape_pct=d.mean(),
                    median_pct=np.median(d),
                    wins=sum(d < 0),
                    p95_pct=delta(b, m, "p95").mean(),
                    scale_error_pct=delta(
                        b, m, "scale10" if source == "Observer" else "scale2"
                    ).mean(),
                    leave_one_out_min=(d.sum() - max(d)) / 5,
                    leave_one_out_max=(d.sum() - min(d)) / 5,
                )
                out.append(row)
                print(source, g, t, m, d.round(3), np.round(list(row.values())[4:], 3))
    with open("summary.csv", "w") as stream:
        writer = csv.DictWriter(stream, out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    summary()
