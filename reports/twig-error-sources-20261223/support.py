"""Softly reduce influence at age 3. Evaluate only later against age 5."""

from evaluate import *


def support(n):
    z = batch(load(n), 3)
    v = estimate(z, rep=False, direct=False)
    m = estimate(z, rep=True, direct=False)
    scores = {
        "all": np.ones(len(z["b"])),
        "geometry": 1 - v["pT"],
        "stereo": 1 - m["pT"],
        "anchor_stereo": 1 - estimate(z)["pT"],
    }
    # Compare with an isotropic robust loss matched to the same weight mass in each birth frame.
    for scope, mask in [("all", np.ones(len(z["b"]), bool)), ("main", z["main"])]:
        mask = mask & (v["depth"] > 0.2)
        ray = v["J"] / np.maximum(norm(v["J"])[:, None], 1.0e-10)
        perp = norm(v["e"] - ray * np.sum(v["e"] * ray, axis=1)[:, None])
        for method, r2 in [("isotropic", norm(v["e"]) ** 2), ("perp", perp**2)]:
            equal = np.ones(len(r2))
            for b in np.unique(z["b"][mask]):
                idx = mask & (z["b"] == b)
                goal = scores["geometry"][idx].sum()
                lo, hi = 1e-10, 1e12
                for _ in range(50):
                    s = np.sqrt(lo * hi)
                    if np.sum(s / (s + r2[idx])) > goal:
                        hi = s
                    else:
                        lo = s
                equal[idx] = s / (s + r2[idx])
            scores[method] = equal
        gt = load(n + "_eval")
        y = gt["future"][z["ids"], 1]
        ok = mask & np.isfinite(y[:, 0])
        q, t = reftruth(gt, dict(z, b=np.where(ok, z["b"], 0)), 5)
        err = line_error(z, q, t, y)
        bad = (err > 2) & ok
        good = (err <= 2) & ok
        for key, w in scores.items():
            yield dict(
                clip=n,
                scope=scope,
                method=key,
                total=mask.sum(),
                mean_weight=w[mask].mean(),
                survivors=ok.sum(),
                bad=bad.sum(),
                bad_mass=w[bad].sum() / w[bad].size,
                good_mass=w[good].mean(),
                bad_share=w[bad].sum() / w[ok].sum(),
            )


if __name__ == "__main__":
    save("support", [row for n in CLIPS for row in support(n)])
