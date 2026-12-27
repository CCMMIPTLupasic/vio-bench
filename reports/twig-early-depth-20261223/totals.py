from stats import np, read, save


def total(rows, kind, steps):
    rows = [r for r in rows if int(r["steps"]) == steps]
    base = {r["route"]: r for r in rows if r["mode"] == "base"}
    out = []
    for mode in sorted(set(r["mode"] for r in rows) - {"base"}):
        d = np.array(
            [
                [
                    100 * (float(r[k]) / float(base[r["route"]][k]) - 1)
                    for k in ("ape", "p95", "scale2")
                ]
                for r in rows
                if r["mode"] == mode
            ]
        )
        out.append(
            dict(
                set=kind,
                steps=steps,
                mode=mode,
                n=len(d),
                wins=sum(d[:, 0] < 0),
                mean_ape=d[:, 0].mean(),
                med_ape=np.median(d[:, 0]),
                mean_p95=d[:, 1].mean(),
                mean_scale=d[:, 2].mean(),
            )
        )
        print(
            kind, mode, steps, d[:, 0].round(2), np.round(list(out[-1].values())[5:], 3)
        )
    return out


if __name__ == "__main__":
    out = []
    for steps in (2, 8):
        out.extend(total(read("rolling") + read("controls"), "rolling", steps))
    for steps in (2, 24, 96):
        for hold in [False, True]:
            a = [
                dict(r, steps=r["limit"], mode=r["frames"])
                for r in read("production")
                if r["route"].startswith("path") == hold
            ]
            out.extend(total(a, "additional" if hold else "batch", steps))
    save("totals", out)
