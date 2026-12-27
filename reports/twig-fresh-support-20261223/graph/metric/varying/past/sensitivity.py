"""Diagnostic controls only. Never feed an oracle or complete-run estimate back to the streaming model."""

from stream import *


def run():
    p, b, d = inputs()
    signals, streamrows = stream(p, b, d)
    f = signals["past_mean"]
    with np.load(HERE.parent / "inputs/twig.npz") as inp:
        a = {k: inp[k] for k in ("gt", "lever", "live")}
    length = ev.norm(np.diff(p[:, 1:4], axis=0))
    mean = np.average(f, weights=length)
    rows = []
    for name, u in [
        ("base", np.ones_like(f)),
        ("causal", f),
        ("constant_uses_end", np.full_like(f, mean)),
        ("center_uses_end", f / mean),
        ("reverse_uses_end", f[::-1]),
    ]:
        rows.append(score(p, u, name, a))
    for w in [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2]:
        rows.append(score(p, 1 + (f - 1) * (w / 0.1), "gain_" + str(w), a))
    for h in [20, 40, 60, 100, 120]:
        other, _ = stream(p, b, d, h)
        rows.append(score(p, other["past_mean"], "h_" + str(h), a))
    save("sensitivity", rows)
    # Isolate change due only to the normalization. Perturb the final quarter of the field at fixed timestamps.
    with open(HERE.parent / "blocks.csv") as src:
        factors = np.array(
            [
                float(r["affine"])
                for r in csv.DictReader(src)
                if r["source"] == "aux" and r["bins"] == "12"
            ]
        )
    _, _, B = basis(len(p) - 1, 12)
    full = multiplier(p, B, factors, 0.1)
    factors[9:] *= 1.05
    alt = multiplier(p, B, factors, 0.1)
    assert np.all(B[:496, 9:] == 0)
    drift = ev.norm(apply(p, full)[:, 1:4] - apply(p, alt)[:, 1:4])
    print("first half, normalization only", drift[496])
    print("max strength", np.max(abs(f - 1)))
    np.savetxt("Tree-Tunnel-past.tum", apply(p, f), fmt="%.12f")
    print(
        "max stored error", abs(np.loadtxt("Tree-Tunnel-past.tum") - apply(p, f)).max()
    )


if __name__ == "__main__":
    run()
