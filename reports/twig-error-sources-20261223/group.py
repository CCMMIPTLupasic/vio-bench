from evaluate import *
from labels import POLYGONS
import cv2


def polygons():
    rows = []
    stats = []
    for packet in [563, 769, 805, 599, 819, 859]:
        a = load(str(packet))
        o = a["o"]
        u = o[:, :2]
        y = o[:, 2:4]
        q = np.einsum("ij,nj->ni", a["R"], rays(u, a["K"]))
        t = np.tile(a["t"], (len(o), 1))
        z = dict(
            u=u,
            y=y,
            rep=np.full(len(o), np.nan),
            direct=y * np.nan,
            b=np.zeros(len(y)),
            q=q,
            t=t,
            d=o[:, 4] * a["fb"],
            K=a["K"],
            fb=a["fb"],
        )
        v = estimate(z)
        rng = np.random.default_rng(42)
        # Standardize residuals along the direction of depth uncertainty.
        e = v["e"]
        J = v["J"]
        length = norm(J)
        ray = J / np.maximum(length[:, None], 1e-8)
        r = e - ray * np.sum(ray * e, 1)[:, None] * (
            1 - 1 / np.sqrt(1 + (0.5 * length[:, None]) ** 2)
        )
        common = neighbors(u, z["b"], r)
        shuffle = neighbors(u[rng.permutation(len(u))], z["b"], r)
        scores = dict(
            residual=norm(e),
            motion=v["pT"],
            neighbors=common,
            shuffle=shuffle,
            combined=common * v["pT"],
        )
        if packet in POLYGONS:
            margin = np.array(
                [
                    cv2.pointPolygonTest(
                        np.array(POLYGONS[packet], np.int32), tuple(pt), True
                    )
                    for pt in y
                ]
            )
        else:
            margin = np.full(len(u), np.nan)
        for i, k in enumerate(a["ids"]):
            rows.append(
                dict(
                    packet=packet,
                    id=k,
                    margin=margin[i],
                    **{key: x[i] for key, x in scores.items()},
                )
            )
    for label, valid in [
        ("769", [769]),
        ("805", [805]),
        ("both", [769, 805]),
        ("unmarked", [563, 599, 819, 859]),
    ]:
        group = [
            r
            for r in rows
            if r["packet"] in valid and (label == "unmarked" or abs(r["margin"]) > 12)
        ]
        inside = np.array([r["margin"] > 12 for r in group])
        for key in scores:
            s = np.array([r[key] for r in group])
            sel = (
                s
                > dict(
                    motion=0.5, residual=2, neighbors=0.3, shuffle=0.3, combined=0.3
                )[key]
            )
            stats.append(
                dict(
                    packet=label,
                    method=key,
                    N=len(s),
                    inside=sum(inside),
                    auc=auc(s, inside),
                    flag_in=sum(inside & sel),
                    flag_out=sum(~inside & sel),
                )
            )
    save("shadow", stats)
    save("shadow_points", rows)


def cluster(n):
    z = batch(load(n), 3)
    v = estimate(z)
    rng = np.random.default_rng(123)
    # Challenge: identical offset on a circular patch vs independent directions.
    rows = []
    for amount in [2.0, 5.0, 10.0]:
        tests = []
        ctrl = []
        for k in np.unique(z["b"]):
            ix = np.flatnonzero((z["b"] == k) & (v["depth"] > 0.2))
            if len(ix) < 12:
                continue
            u = z["u"][ix]
            b = z["b"][ix]
            r = v["e"][ix]
            for _ in range(5):
                mid = u[rng.integers(len(ix))]
                mask = norm(u - mid) < 60
                if mask.sum() < 4:
                    continue
                theta = rng.uniform(-np.pi, np.pi, len(ix))
                indiv = amount * np.column_stack((np.cos(theta), np.sin(theta)))
                same = indiv.copy()
                same[mask] = indiv[np.flatnonzero(mask)[0]]
                for offset, target in [(same, tests), (indiv, ctrl)]:
                    result = neighbors(u, b, r + mask[:, None] * offset)
                    target.extend(result[mask])
        score = np.r_[tests, ctrl]
        rows.append(
            dict(
                scene=n,
                shift=amount,
                N=len(tests),
                auc=auc(score, np.arange(len(score)) < len(tests)),
                recall=np.mean(np.array(tests) > 0.3),
                false_alarm=np.mean(np.array(ctrl) > 0.3),
            )
        )
    return rows


if __name__ == "__main__":
    polygons()
    save("cluster", sum([cluster(n) for n in CLIPS], []))
