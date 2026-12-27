from pathlib import Path
import cv2, numpy as np
from scipy.stats import rankdata
from belief import infer, modes, previous, solve, norm
from pipeline import load, save, fb
from mixture import design, posterior
from labels import POLYGONS


def measure(n, packet):
    a = load(n)
    k = dict(np.load("bank/" + n + ".npz"))
    p = np.load("bank/" + n + "_pick.npy")
    history = {}
    last = {}
    results = []
    tracks = []
    for j in range(0, 12, 2):
        z = np.load(f"inputs/{n}_{packet}_{j:02}.npz")
        i = int(z["i"])
        o = z["ct"]
        ids = z["ids"]
        t = modes(a, k, i, p[i])
        if t is None:
            history = {}
            last = {}
            continue
        h = previous(ids, history, len(t))
        scores = infer(n, a, i, t, o, h)
        K = a["K"]
        R = a["R"][i]
        x = {m: q[:, 0] for m, q in scores.items() if m != "neighbors"}
        A, b = design(o, K, R, fb(n))
        mass = np.r_[np.full(len(t), 0.9 / len(t)), 0.1]
        post, _, e = posterior(A, b, t, mass)
        x["old"] = post[:, 0]
        x["hard"] = ((post[:, 0] >= 0.8) & (e[:, 0] < 9)).astype(float)
        x["conf"] = z["confidence"].astype(float)
        x["all"] = np.ones(len(o))
        if j == 10 and packet in [769, 805]:
            for r in [20, 80]:
                x[f"area{r}"] = infer(n, a, i, t, o, h, radius=r)["area"][:, 0]
        seen = np.array([v in last for v in ids])
        carry = {
            m: np.array([last[v][m] if v in last else 0.5 for v in ids])
            for m in ["conf", "old", "hard", "now", "area", "rec", "joint", "prior"]
        }
        # On the matched subset only recurring tracks enter the estimator.
        for when, weights, mask in [
            ("current", x, np.ones(len(o), bool)),
            ("past", dict(all=x["all"], **carry), seen),
        ]:
            if mask.sum() < 12:
                continue
            for init, seed in [("zero", np.zeros(3)), ("klt", t[0])]:
                for m, w in weights.items():
                    if m in ("area20", "area80"):
                        continue
                    ww = w[mask]
                    used = ww.sum() ** 2 / max(1e-10, ww @ ww)
                    estimate = solve(o[mask], K, R, ww, seed) if used >= 6 else None
                    results.append(
                        dict(
                            n=n,
                            packet=packet,
                            j=j,
                            i=i,
                            N=mask.sum(),
                            timing=when,
                            method=m,
                            init=init,
                            effective=used,
                            step=norm(estimate + R @ a["lever"] - a["lever"])
                            if estimate is not None
                            else np.nan,
                            klt=norm(k["x"][i, p[i]]),
                        )
                    )
        if j == 10 and packet in (769, 805):
            for u, idx in enumerate(ids):
                tracks.append(
                    dict(
                        packet=packet,
                        id=idx,
                        age=z["age"][u],
                        x=o[u, 2],
                        y=o[u, 3],
                        depth=1 / o[u, 4],
                        neighbors=scores["neighbors"][u],
                        seen=int(seen[u]),
                        **{m: w[u] for m, w in x.items()},
                        other=scores["joint"][u, 1],
                        outlier=scores["joint"][u, -1],
                        **{
                            "lag_" + m: w[u] if seen[u] else np.nan
                            for m, w in carry.items()
                        },
                    )
                )
        history = dict(zip(ids, scores["now"]))
        last = {v: {m: q[u] for m, q in x.items()} for u, v in enumerate(ids)}
    # All predictions above precede labels and reference access.
    for r in tracks:
        r["margin"] = cv2.pointPolygonTest(
            np.array(POLYGONS[packet], np.int32), (r["x"], r["y"]), True
        )
    gt = np.load(f"inputs/{n}_truth.npy")
    for r in results:
        r["truth"] = gt[r["i"]]
    return results, tracks


def summarize(tracks, out):
    labels = []
    for pkt in [769, 805, 0]:
        rows = [
            r
            for r in tracks
            if (not pkt or pkt == r["packet"]) and abs(r["margin"]) > 12
        ]
        for m in list(rows[0])[8:]:
            if m in ["margin", "other", "outlier"]:
                continue
            x = np.array([r[m] for r in rows])
            ok = np.isfinite(x)
            good = np.array([r["margin"] < 0 for r in rows])[ok]
            x = x[ok]
            u = x[good]
            v = x[~good]
            auc = (rankdata(x)[good].sum() - len(u) * (len(u) + 1) / 2) / (
                len(u) * len(v)
            )
            labels.append(
                dict(
                    packet=pkt,
                    method=m,
                    N_in=len(v),
                    N_out=len(u),
                    avg_in=v.mean(),
                    avg_out=u.mean(),
                    in80=sum(v >= 0.8),
                    out80=sum(u >= 0.8),
                    in20=sum(v <= 0.2),
                    out20=sum(u <= 0.2),
                    brier=np.mean((x - good) ** 2),
                    auc=auc,
                )
            )
    save("polygons", labels)
    agg = []
    for scene, packets in [
        ("shadow", [769, 805]),
        ("control", [563, 599, 819, 859]),
    ] + [(str(p), [p]) for p in (563, 769, 805, 599, 819, 859)]:
        keys = sorted(set((r["timing"], r["init"], r["method"]) for r in out))
        for timing, init, m in keys:
            rows = [
                r
                for r in out
                if r["packet"] in packets
                and (r["timing"], r["init"], r["method"]) == (timing, init, m)
            ]
            y = np.array([r["truth"] for r in rows])
            e = abs(np.array([r["step"] for r in rows]) - y)
            agg.append(
                dict(
                    scene=scene,
                    timing=timing,
                    init=init,
                    method=m,
                    N=len(rows),
                    missing=sum(~np.isfinite(e)),
                    mae_mm=1000 * np.nanmean(e),
                    bad=sum(e > np.maximum(0.05, 0.3 * y)),
                    klt_mm=1000 * np.mean(abs(np.array([r["klt"] for r in rows]) - y)),
                )
            )
    save("comparison", agg)


if __name__ == "__main__":
    out = []
    tracks = []
    for path in sorted(Path("inputs").glob("*_???_10.npz")):
        n, packet, _ = path.stem.split("_")
        r, t = measure(n, int(packet))
        out += r
        tracks += t
    save("steps", out)
    save("tracks", tracks)
    summarize(tracks, out)
