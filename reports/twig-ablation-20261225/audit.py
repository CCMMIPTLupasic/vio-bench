"""Cross-check older runs and truncate the replay inputs before publication."""

from ablate import (
    cases,
    course_updates,
    read,
    replay,
    root,
    write,
    reference,
    routes,
    np,
)
from aggregate import read as table


def audit():
    metrics = table("metrics.csv", ["route", "tag"])
    roles = table("roles.csv", ["route", "mode"])
    assert set(metrics) == {(n, k) for n in routes for k in cases}
    vis = table("visual/visual.csv", ["route", "steps", "mode"])
    assert len(vis) == 144
    for (n, t, k), r in vis.items():
        assert r["obs"] == vis[n, t, "V0"]["obs"]
    for n in routes:
        for tag, mode in [
            ("K0", "bias_only"),
            ("Kall", "no_klt"),
            ("Kzero", "raw_gyro"),
            ("B0", "base"),
        ]:
            np.testing.assert_allclose(
                float(metrics[n, tag]["ape"]),
                float(roles[n, mode]["ape"]),
                atol=1.0e-8,
                rtol=0.0,
            )
        np.testing.assert_allclose(
            float(metrics[n, "F11"]["ape"]),
            float(reference[n, "C3"]["ape"]),
            atol=1.0e-8,
            rtol=0.0,
        )
        for tag in cases:
            r = metrics[n, tag]
            assert (r["poses"], r["paired"]) == (
                metrics[n, "B0"]["poses"],
                metrics[n, "B0"]["paired"],
            )
            if tag not in ("J0", "H", "K0", "Kall", "Kzero"):
                assert r["support"] == metrics[n, "B0"]["support"]
    print(
        "114 full trajectory scores, 144 clip scores, 30 historical comparisons OK",
        flush=True,
    )
    stats = []
    for n in ("rosario", "winter", "m3ed"):
        a = read(n)
        for k in ("gt", "lever", "live"):
            del a[k]
        for count in (119, 201):
            end = a["native"][count - 1, 0]
            clip = {k: a[k][a["stamps"] <= end] for k in ("stamps", "rates", "acc")}
            clip.update(
                K=a["K"],
                T=a["T"],
                native=a["native"][:count],
                projected=a["projected"][:count],
                head=a["head"][:count],
                at=a["at"][:count],
                obs={k: v for k, v in a["obs"].items() if k < count - 2},
            )
            clip["edges"] = a["edges"][a["edges"][:, 0] < count]
            clip["pairs"] = a["pairs"][
                : int(clip["edges"][-1, 1]) if len(clip["edges"]) else 0
            ]
            updates = course_updates(clip)
            for tag in ("B0", "S0", "F01", "Med3", "L"):
                p, _ = replay(clip, updates, tag)
                full = np.load(root / "runs" / f"{n}-{tag}.npy")
                np.testing.assert_array_equal(p, full[:count])
                stats.append(dict(route=n, tag=tag, count=count, identical=True))
    write(root / "prefix.csv", stats)
    print("Exact prefix matches:", len(stats))


if __name__ == "__main__":
    audit()
