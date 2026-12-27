from experiment import *
from pipeline import save
from proposals import norm


def windows():
    rows = []
    for n in ("winter", "summer"):
        a = load(n)
        _, h, C, props = data(n)
        gt = np.load("inputs/" + n + "_truth.npy")
        for path in sorted(Path("inputs").glob(n + "_*_*.npz")):
            z = np.load(path)
            i = int(z["i"])
            pkt = int(path.stem.split("_")[1])
            shadow = n == "winter" and pkt in (769, 805)
            short = pair(a, i)
            for tag, o in [
                ("klt", short),
                ("ct", z["ct"]),
                ("joint", np.vstack((short, z["ct"]))),
            ]:
                result = solve(o, a, n, i, C[i + 1], h[i], props[i])
                errors = {
                    k: abs(norm(v) * a["dt"][i] - norm(gt[i + 1] - gt[i])) * 1000
                    for k, v in result.items()
                }
                rows.append(
                    dict(scene=n, window=pkt, shadow=shadow, i=i, tracks=tag, **errors)
                )
    save("windows", rows)
    summary = []
    for shadow in (True, False):
        for tag in ("klt", "ct", "joint"):
            trials = [r for r in rows if r["shadow"] == shadow and r["tracks"] == tag]
            summary.append(
                dict(
                    shadow=shadow,
                    tracks=tag,
                    n=len(trials),
                    **{k: np.mean([r[k] for r in trials]) for k in errors},
                )
            )
    save("window_summary", summary)


if __name__ == "__main__":
    windows()
