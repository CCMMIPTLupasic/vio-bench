from pathlib import Path
import numpy as np
from bench import save
import csv


def summary():
    data = {}
    for file in ("metrics.csv", "diagnostics.csv"):
        for r in csv.DictReader(Path(file).read_text().splitlines()):
            data[r["route"], r["mode"]] = r
    routes = sorted(set(k[0] for k in data))
    out = []
    for base, modes in {
        "base": [
            "endpoint",
            "base+endpoint",
            "layers",
            "base+split",
            "base+vector",
            "layers+split",
            "layers+vector",
        ],
        "base+endpoint": ["endpoint"],
        "layers": ["layers+split", "layers+vector", "discard", "endpoint"],
        "layers+split": ["layers+vector"],
        "layers+vector": ["discard", "endpoint"],
    }.items():
        for mode in modes:

            def values(k):
                return np.array(
                    [
                        100 * (float(data[n, mode][k]) / float(data[n, base][k]) - 1)
                        for n in routes
                    ]
                )

            d = values("ape")
            row = dict(
                baseline=base,
                mode=mode,
                ape_mean=d.mean(),
                ape_median=np.median(d),
                wins=int(np.sum(d < 0)),
                **{
                    k: values(k).mean()
                    for k in (
                        "across2",
                        "across10",
                        "along2",
                        "along10",
                        "p95",
                        "scale10",
                    )
                },
            )
            out.append(row)
            print(base, mode, np.round(list(row.values())[2:], 2))
    save("summary", out)
    for n in routes:
        print(
            n,
            *[
                round(float(data[n, m]["ape"]), 5)
                for m in [
                    "base",
                    "layers",
                    "layers+split",
                    "layers+vector",
                    "discard",
                    "endpoint",
                ]
            ],
        )


if __name__ == "__main__":
    summary()
