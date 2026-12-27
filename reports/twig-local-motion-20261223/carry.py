"""One step of memory for the same CoTracker ID. No current destination in priors."""

from pathlib import Path
import numpy as np
from evaluate import save
from local import score_model, normalize, density, predict
from labels import POLYGONS
import cv2


def prior(ids, last, pi, amount):
    if pi.shape[1] != 2:
        return pi.copy()
    memory = np.array([last.get(u, p) for u, p in zip(ids, pi)])
    return normalize((1 - amount) * pi + amount * memory)


def remember(ids, flow, v, p, count):
    if p.shape[1] != 2:
        return {}
    z = 0.95 * density(flow[:, None, :] - v) * p
    outlier = 0.05 * density(flow, 12.0)
    reliable = (
        (count >= 6)
        & (z.sum(1) > outlier)
        & (np.linalg.norm(v[:, 0] - v[:, 1], axis=1) > 2)
    )
    return dict(zip(ids[reliable], normalize(z)[reliable]))


def thin(src, count):
    keep = []
    for i, point in enumerate(src[:, :2]):
        if count[i] < 6:
            continue
        if not keep or np.min(np.linalg.norm(src[keep, :2] - point, axis=1)) >= 8:
            keep.append(i)
    return set(keep)


def run():
    rows = []
    for file in sorted(Path("inputs").glob("*_00.npz")):
        packet = int(file.stem.split("_")[1])
        history = {"frame": {}, "shared": {}, "static_free": {}, "shuffled": {}}
        for j in range(0, 12, 2):
            stem = file.stem[:-2] + f"{j:02d}"
            a = dict(np.load("inputs/" + stem + ".npz"))
            ids = a["ids"]
            count, out = predict(a)
            unique = thin(a["src"], count)
            for name, last in history.items():
                v, pi = out[name if name != "shuffled" else "static_free"]
                if name == "shuffled":
                    keys = [i for i in ids if i in last]
                    order = np.random.default_rng(packet + j).permutation(keys)
                    last = {i: last[k] for i, k in zip(keys, order)}
                priors = {x: prior(ids, last, pi, x) for x in [0, 0.25, 0.5, 0.75]}
                target = np.load("inputs/" + stem + "_target.npy")
                flow = target - a["src"][:, :2]
                for x, p in priors.items():
                    nll, e = score_model(flow, v, p)
                    for i, u in enumerate(ids):
                        if count[i] < 6:
                            continue
                        edge = (
                            packet in POLYGONS
                            and j == 10
                            and abs(
                                cv2.pointPolygonTest(
                                    np.array(POLYGONS[packet], np.int32),
                                    tuple(target[i]),
                                    True,
                                )
                            )
                            <= 12
                        )
                        rows.append(
                            dict(
                                packet=packet,
                                j=j,
                                id=u,
                                name=name,
                                weight=x,
                                edge=int(edge),
                                unique=int(i in unique),
                                p0=p[i, 0],
                                seen=int(u in last and pi.shape[1] == 2),
                                nll=nll[i],
                                error=e[i],
                            )
                        )
                history[name] = remember(ids, flow, v, pi, count)
    save("memory_tracks", rows)
    summary = []
    for name in history:
        for x in priors:
            sub = [r for r in rows if r["weight"] == x and r["name"] == name]
            for label, check in [
                ("edge", lambda r: r["edge"]),
                ("thin_edge", lambda r: r["edge"] and r["unique"]),
                ("thin", lambda r: r["packet"] in POLYGONS and r["unique"]),
                ("winter", lambda r: r["packet"] in POLYGONS),
                ("control", lambda r: r["packet"] not in POLYGONS),
                ("seen", lambda r: r["seen"] and r["packet"] in POLYGONS),
                ("769", lambda r: r["packet"] == 769),
                ("805", lambda r: r["packet"] == 805),
            ]:
                use = [r for r in sub if check(r)]
                if not use:
                    continue
                e = np.array([r["error"] for r in use])
                summary.append(
                    dict(
                        method=name,
                        weight=x,
                        scene=label,
                        N=len(e),
                        seen=sum(r["seen"] for r in use),
                        nll=np.mean([r["nll"] for r in use]),
                        mae=e.mean(),
                        median=np.median(e),
                        over3=sum(e > 3),
                    )
                )
    save("memory", summary)


if __name__ == "__main__":
    run()
