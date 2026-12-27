from analyze import *


def process():
    rows = read("labels")
    results = []
    direction = []
    output = []
    for h in (20, 40):
        segment = [
            r for r in rows if int(r["h"]) == h and np.isfinite(float(r["future"]))
        ]
        for branch in ("full", "car", "spot"):
            part = [
                r
                for r in segment
                if (
                    "full"
                    if r["branch"] == "full"
                    else "spot"
                    if r["route"].startswith("spot")
                    else "car"
                )
                == branch
            ]
            for key in [
                "survival",
                "short",
                "radius",
                "fb",
                "depth",
                "near",
                "far",
                "parallax",
                "scatter",
                "affine",
                "total",
            ]:
                for route in sorted(set(r["route"] for r in part)):
                    records = [r for r in part if r["route"] == route]
                    sections = {"all": records}
                    if branch == "full":
                        sections.update(
                            first=records[: len(records) // 2],
                            second=records[len(records) // 2 :],
                            moving=[r for r in records if float(r["speed"]) >= 3],
                        )
                    for name, subset in sections.items():
                        x = rankdata(col(subset, key))
                        y = rankdata(col(subset, "future"))
                        direction.append(
                            dict(
                                h=h,
                                branch=branch,
                                route=route,
                                segment=name,
                                key=key,
                                N=len(x),
                                rho=np.corrcoef(x, y)[0, 1],
                            )
                        )
            if branch != "full":
                continue
            groups2 = dict(groups, all=sum(groups.values(), []))
            for k, keys in [("zero", []), ("mean", [])] + list(groups2.items()):
                preds = []
                truth = []
                for test in part:
                    train = [r for r in part if int(r["stop"]) + h <= int(test["stop"])]
                    if len(train) < 10:
                        continue
                    y = float(test["future"])
                    if k == "zero":
                        pred = 0.0
                    elif k == "mean":
                        pred = float(np.mean(col(train, "future")))
                    else:
                        pred = predict(
                            train,
                            [test],
                            keys if k in ("motion", "all") else groups["motion"] + keys,
                        )[0]
                    preds.append(pred)
                    truth.append(y)
                err = np.array(preds) - truth
                results.append(
                    dict(
                        h=h,
                        model=k,
                        n=len(err),
                        mae=abs(err).mean(),
                        rmse=np.sqrt(np.mean(err**2)),
                    )
                )
            if h != 20:
                continue
            # Transfer controls use no Tree Tunnel labels for training.
            for subset in ("mixed", "car"):
                train = [
                    r
                    for r in segment
                    if r["route"] != "m3ed"
                    and (subset == "mixed" or not r["route"].startswith("spot"))
                ]
                for k, keys in [("zero", [])] + list(groups2.items()):
                    pred = (
                        predict(
                            train,
                            part,
                            keys if k in ("motion", "all") else groups["motion"] + keys,
                        )
                        if keys
                        else np.zeros(len(part))
                    )
                    err = pred - col(part, "future")
                    output.append(
                        dict(
                            source=subset,
                            model=k,
                            n=len(err),
                            mae=abs(err).mean(),
                            rmse=np.sqrt(np.mean(err**2)),
                        )
                    )
    save("walk_forward", results)
    save("stability", direction)
    save("transfer_tree", output)


if __name__ == "__main__":
    process()
