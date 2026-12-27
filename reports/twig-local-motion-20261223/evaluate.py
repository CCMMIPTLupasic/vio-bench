from pathlib import Path
import numpy as np, cv2, csv
from labels import POLYGONS
from local import predict, score_model


def save(path, rows):
    with open(path + ".csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def assess(path, radius):
    a = dict(np.load(path))
    _, packet, j = path.stem.split("_")
    packet = int(packet)
    j = int(j)
    count, pred = predict(a, radius)
    target = np.load(path.with_name(path.stem + "_target.npy"))
    f = target - a["src"][:, :2]
    rows = []
    for i, idx in enumerate(a["ids"]):
        row = dict(
            packet=packet,
            j=j,
            id=idx,
            radius=radius,
            count=count[i],
            x=a["src"][i, 0],
            y=a["src"][i, 1],
            dx=f[i, 0],
            dy=f[i, 1],
            margin=np.nan,
        )
        if packet in POLYGONS and j == 10:
            row["margin"] = cv2.pointPolygonTest(
                np.array(POLYGONS[packet], np.int32), tuple(target[i]), True
            )
        rows.append(row)
    for m, (v, p) in pred.items():
        loss, e = score_model(f, v, p)
        for i, r in enumerate(rows):
            r[m] = loss[i]
            r[m + "_e"] = e[i]
            if m in ["flow2", "shared", "static_free"]:
                for k in [0, 1]:
                    for label, val in zip(
                        ["x", "y", "p"],
                        [*v[i, k], p[i, k]] if v.shape[1] > k else [np.nan] * 3,
                    ):
                        r[f"{m}_{k}{label}"] = val
    return rows, list(pred)


def run():
    out = []
    summary = []
    for radius in [60, 40, 80]:
        records = []
        for path in sorted(Path("inputs").glob("*.npz")):
            if radius != 60 and path.stem not in ["winter_769_10", "winter_805_10"]:
                continue
            r, names = assess(path, radius)
            records += r
        out += records
        column = lambda k: np.array([x[k] for x in records])
        pkt = column("packet")
        distance = column("margin")
        edge = abs(distance) <= 12
        cases = dict(
            edge=edge,
            edge769=edge & (pkt == 769),
            edge805=edge & (pkt == 805),
            inside=distance > 12,
            outside=distance < -12,
        )
        if radius == 60:
            cases.update(
                windows=np.isin(pkt, [769, 805]), control=~np.isin(pkt, [769, 805])
            )
            for packet in np.unique(pkt):
                cases[str(packet)] = pkt == packet
        for scene, mask in cases.items():
            use = mask & (column("count") >= 6)
            if not use.any():
                continue
            for m in names:
                l = column(m)[use]
                e = column(m + "_e")[use]
                summary.append(
                    dict(
                        radius=radius,
                        scene=scene,
                        method=m,
                        N=len(l),
                        total=mask.sum(),
                        nll=l.mean(),
                        med=np.median(l),
                        top1_med=np.median(e),
                        top1_mae=e.mean(),
                        top1_over3=sum(e > 3),
                    )
                )
    save("tracks", out)
    save("comparison", summary)


if __name__ == "__main__":
    run()
