from metric import *
from concurrent.futures import ProcessPoolExecutor


def per_case(case):
    s, n = case
    a, m, i, j, ix, g, clock, gt, q = geometry(s, n)
    signed = transverse_gt(a, a["src"], a["s"], a["t"])
    y = a["target"]
    val, N, valid = prior(a)
    err = signed(y)
    corrected = signed(y - val[:, None] * N)
    pred = err - corrected
    sel = m & valid & (a["age"] >= 6) & np.isfinite(err + pred)
    # Compare each track against a different one of identical age and underlying motion.
    key = 100 * a["s"] + a["t"]
    row = np.flatnonzero(sel)
    idx = row[np.argsort(key[row], kind="stable")]
    rows = []
    rng = np.random.default_rng(42)
    for block in np.split(idx, np.flatnonzero(np.diff(key[idx])) + 1):
        if len(block) < 5:
            continue
        ref = err[block]
        signal = pred[block]
        # Permute the actual vector correction so different epipolar normals are handled correctly.
        order = rng.permutation(block)
        perm = np.empty(len(block), int)
        perm[np.searchsorted(block, order)] = np.roll(order, 1)
        assert not np.any(perm == block)
        rows.append(np.c_[block, perm, ref - ref.mean(), signal - signal.mean()])
    if not rows:
        return None
    r = np.vstack(rows)
    block, perm = r[:, :2].astype(int).T
    shuffled = y.copy()
    shuffled[block] -= val[perm, None] * N[perm]
    return np.c_[
        err[block], corrected[block], signed(shuffled)[block], r[:, 2:], pred[block]
    ]


def summary(name, b):
    e, z, sh, ec, pc, p = b.T
    result = dict(
        group=name,
        N=len(b),
        corr=np.corrcoef(e, p)[0, 1],
        centered_corr=np.corrcoef(ec, pc)[0, 1],
        sign=np.mean(np.sign(e) == np.sign(p)),
        gain=np.mean(abs(e) > abs(z)),
    )
    for k, t in [("raw", e), ("prior", z), ("shuffle", sh)]:
        result[k + "_mae"] = abs(t).mean()
        result[k + "_p95"] = np.percentile(abs(t), 95)
        result[k + "_over2"] = (abs(t) > 2).mean()
    return result


if __name__ == "__main__":
    data = cases()
    with ProcessPoolExecutor(3) as pool:
        out = list(pool.map(per_case, data))
    rows = []
    for group in (
        "car",
        "spot",
        "m3ed",
        "ponds",
        "long",
        "sand",
        "spot_easy",
        "spot_hard",
    ):
        b = np.vstack(
            [
                u
                for (_, n), u in zip(data, out)
                if u is not None
                and group in (n, "spot" if n.startswith("spot") else "car")
            ]
        )
        rows.append(summary(group, b))
    save("drift", rows)
