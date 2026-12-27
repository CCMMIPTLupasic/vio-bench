from soft import Evidence
import numpy as np
from proposals import norm, candidates
from pathlib import Path
import csv
from concurrent.futures import ProcessPoolExecutor


def save(path, rows):
    with open(path + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def run(path):
    a = dict(np.load(path))
    h = np.load(path.with_name(path.stem + "_prior.npy"))
    _, packet, j = path.stem.split("_")
    out = []
    for source in ["joint", "ct", "short"]:
        e = Evidence(a, source)
        keys = ["ct", "short"] if source == "joint" else [source]
        pool = np.vstack([candidates(a[k], a["K"], a["R"])[0] for k in keys]) + e.arm
        assert len(pool) > 0
        configs = [
            ("points", "none", 0.25),
            ("product", "none", 0.25),
            ("regional", "none", 0.25),
            ("regional", "imu", 0.25),
            ("regional", "zero", 0.25),
        ]
        if source == "joint":
            configs += [
                ("product", "imu", 0.25),
                ("points", "imu", 0.25),
                ("regional", "imu", 0.10),
                ("regional", "imu", 0.5),
            ]
        for form, prior, scale in configs:
            h0 = {"none": None, "imu": h, "zero": np.zeros(3)}[prior]
            seeds = [np.zeros(3), *pool]
            if prior == "imu":
                seeds.append(h)
            sol = e.solve(seeds, h0, scale, form)
            best, x = sol[0]
            other = [(v, y) for v, y in sol if norm(y - x) > 0.04]
            initial = np.zeros(3) if h0 is None else h0
            single = e.solve([initial], h0, scale, form)[0][1]
            row = dict(
                packet=int(packet),
                j=int(j),
                source=source,
                form=form,
                prior=prior,
                scale=scale,
                x=x[0],
                y=x[1],
                z=x[2],
                step=norm(x),
                init_only=norm(single),
                imu=norm(h),
                dt=e.time,
                nearest=norm(pool - x).min(),
                alt=norm(other[0][1]) if other else np.nan,
                gap=other[0][0] - best if other else np.nan,
            )
            out.append(row)
    # Reference only for reporting.
    y = float(np.load(path.with_name(path.stem + "_truth.npy")))
    for r in out:
        r["truth"] = y
    return out


def report(rows):
    out = []
    for scene, packets in [("shadow", [805, 769]), ("other", [563, 599, 819, 859])]:
        selected = [r for r in rows if r["packet"] in packets]
        for key in sorted(
            {(x["source"], x["form"], x["prior"], x["scale"]) for x in selected}
        ):
            rr = [
                r
                for r in selected
                if (r["source"], r["form"], r["prior"], r["scale"]) == key
            ]

            def col(m):
                return np.array([r[m] for r in rr])

            truth = col("truth")
            lim = np.maximum(0.05, 0.3 * truth)
            err = abs(col("step") - truth)
            out.append(
                dict(
                    scene=scene,
                    source=key[0],
                    form=key[1],
                    prior=key[2],
                    scale=key[3],
                    N=len(rr),
                    bad=sum(err > lim),
                    mae_mm=err.mean() * 1000,
                    init_bad=sum(abs(col("init_only") - truth) > lim),
                    init_mm=abs(col("init_only") - truth).mean() * 1000,
                    imu_mm=abs(col("imu") - truth).mean() * 1000,
                    alt=sum(np.isfinite(col("alt"))),
                    change_mm=np.median(col("nearest")) * 1000,
                )
            )
    save("summary", out)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(run, sorted(Path("inputs").glob("*.npz"))), [])
    save("steps", rows)
    report(rows)
