from metric import *
from concurrent.futures import ProcessPoolExecutor


def load_rows(name):
    with open(HERE / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def audit(case):
    s, n = case
    if s.startswith("new"):
        Z = np.load(HERE / s / (n + "-result.npz"))
        x = Z["x"]
        y = Z["d"]
        ids = Z["ids"]
        q = Z["q"]
        clock = Z["clock"]
        gt = Z["gt"]
    else:
        a, m, i, j, ix, g, clock, gt, q = geometry(s, n)
        ds = np.load(EXT / s / "samples" / (n + ".npz"))["d"]
        x, y, ids, _ = auxiliary(a, q, g, clock, ds)
    rows = []
    for threshold in [3, 3.5, 4, 4.5, 5, 6]:
        use = x > threshold
        k, b, N = robust(x[use], y[use], ids[use], True)
        ape, rpe, scale = score(q * k, gt, clock)
        ref, ref_r, ref_s = score(q, gt, clock)
        if threshold == 4:
            rec = next(
                r
                for r in load_rows("check" if s.startswith("new") else "metric")
                if r["series"] == s
                and r["route"] == n
                and r["mode"] == "aux_near_affine"
            )
            np.testing.assert_allclose(
                [k, b, ape],
                [float(rec[l]) for l in ["factor", "bias", "ape"]],
                atol=1e-8,
            )
            # Known affine relation, unequal observation counts, one row per sample.
            X = np.arange(5, 45, 0.1)
            Y = X / 1.07 + 0.32
            np.testing.assert_allclose(
                robust(X, Y, np.arange(len(X)) // 3, True)[:2], [1.07, 0.32], atol=1e-8
            )
            np.testing.assert_allclose(scale * k, ref_s, atol=1e-8)
        rows.append(
            dict(
                series=s,
                route=n,
                threshold=threshold,
                tracks=N,
                base=ref,
                after=ape,
                ape_gain=100 * (1 - ape / ref),
                rpe_gain=100 * (1 - rpe / ref_r),
                initial_error=abs(ref_s - 1) * 100,
                final_error=abs(scale - 1) * 100,
            )
        )
    return rows


if __name__ == "__main__":
    newcases = [
        (r["series"], r["route"]) for r in load_rows("check") if r["mode"] == "base"
    ]
    for n, start1, start2 in zip(
        ["m3ed", "long", "sand", "ponds"], [0, 0, 144, 240], [104, 90, 1190, 1580]
    ):
        starts = [
            int(line.split(":")[1])
            for p in ROOT.glob("*/clips.txt")
            for line in p.read_text().split()
            if line.split(":")[0] == n
        ]
        assert min(np.diff(sorted(starts + [start1, start2]))) >= 84
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(audit, cases() + newcases), [])
    save("audit", rows)
    summary = []
    for group in ("car", "new", "spot", "m3ed", "tree_all"):
        for th in [3, 3.5, 4, 4.5, 5, 6]:
            part = [
                r
                for r in rows
                if r["threshold"] == th
                and group
                in (
                    (
                        "new"
                        if r["series"].startswith("new")
                        else "spot"
                        if r["route"].startswith("spot")
                        else "car"
                    ),
                    ("tree_all" if r["route"] == "m3ed" else ""),
                    (
                        "m3ed"
                        if r["route"] == "m3ed" and not r["series"].startswith("new")
                        else ""
                    ),
                )
            ]
            summary.append(
                dict(
                    group=group,
                    threshold=th,
                    N=len(part),
                    wins=sum(r["ape_gain"] > 0 for r in part),
                    worst=min(r["ape_gain"] for r in part),
                    **{
                        k: np.median([r[k] for r in part])
                        for k in [
                            "ape_gain",
                            "rpe_gain",
                            "initial_error",
                            "final_error",
                            "base",
                            "after",
                        ]
                    },
                )
            )
    save("summary", summary)
