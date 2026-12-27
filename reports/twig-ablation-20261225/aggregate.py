from ablate import write, root, csv, np


def read(name, keys):
    with open(root / name) as f:
        rows = list(csv.DictReader(f))
    out = {tuple(row[k] for k in keys): row for row in rows}
    assert len(out) == len(rows)
    return out


def compare(data, names, keys, variants):
    rows = []
    for tag, ref in variants:
        D = {"tag": tag, "ref": ref, "n": len(names)}
        for key in keys:
            xy = np.array([[float(data[n, k][key]) for k in (tag, ref)] for n in names])
            assert np.isfinite(xy).all() and (xy[:, 1] > 0).all()
            delta = 100 * (xy[:, 0] / xy[:, 1] - 1)
            if key == "ape":
                D.update(
                    worse=int((delta > 1e-7).sum()),
                    better=int((delta < -1e-7).sum()),
                    high=max(delta),
                    low=min(delta),
                )
            D[key] = np.median(delta)
        rows.append(D)
    return rows


if __name__ == "__main__":
    data = read("metrics.csv", ["route", "tag"])
    names = sorted({n for n, _ in data})
    keys = [
        "ape",
        "p95",
        "along2",
        "across2",
        "along10",
        "across10",
        "scale2",
        "scale10",
    ]
    variants = [(k, "B0") for n, k in data if n == names[0] and k != "B0"]
    variants += [
        ("F10", "F11"),
        ("F01", "F11"),
        ("F00", "F11"),
        ("F00", "F10"),
        ("F00", "F01"),
        ("S0", "R0"),
        ("Kall", "K0"),
        ("K0", "J0"),
    ]
    if (names[0], "Med3") in data:
        variants += [
            ("Med3", "F11"),
            ("Med3", "F10"),
            ("Med12", "Med3"),
            ("Med12", "J0"),
        ]
    stats = compare(data, names, keys, variants)
    write(root / "paired.csv", stats)
    for r in stats:
        print(
            r["tag"],
            r["ref"],
            r["worse"],
            *[round(r[k], 2) for k in ("ape", "p95", "along10", "across10", "scale10")],
        )
    vis = read("visual/visual.csv", ["route", "steps", "mode"])
    allrows = []
    for steps in ("2", "8"):
        inputs = {(n, k): r for (n, t, k), r in vis.items() if t == steps}
        names = sorted({n for n, k in inputs})
        assert len(names) == 18
        for row in compare(
            inputs,
            names,
            ["ape", "p95", "rpe", "scale2"],
            [(k, "V0") for k in ("V1", "V2", "V3")],
        ):
            row["steps"] = steps
            row["line_search_stops"] = sum(
                int(inputs[n, row["tag"]]["failed"]) for n in names
            )
            row["base_stops"] = sum(int(inputs[n, "V0"]["failed"]) for n in names)
            allrows.append(row)
            print(
                steps,
                row["tag"],
                row["worse"],
                *[
                    round(row[k], 2)
                    for k in (
                        "ape",
                        "p95",
                        "rpe",
                        "scale2",
                        "low",
                        "high",
                        "line_search_stops",
                        "base_stops",
                    )
                ],
            )
    write(root / "visual/paired.csv", allrows)
