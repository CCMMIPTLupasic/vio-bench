from sample import Path, np, task

root = Path("../twig-scale-night-20261221/frames/m3ed")
imu = np.load(root / "imu.npz")
gt = np.load(root / "reference.npz")["gt"]
for name in ["pathA", "pathB"]:
    d = dict(np.load("../twig-ct3-depth-20261222/inputs/" + name + ".npz"))
    m = d["meta"]
    start = int(m["source"].min())
    length = int(m["target"].max()) + 1 - start
    slim = np.empty(len(m), dtype=[(k, "i8") for k in ("point_id", "source", "target")])
    time = imu["clock"][start - 34 : start - 34 + length]
    for k in slim.dtype.names:
        slim[k] = m[k].astype(int)
        if k != "point_id":
            slim[k] -= start
            np.testing.assert_allclose(time[slim[k]], m[k + "_s"])
    ok = (slim["target"] - slim["source"]) <= 9
    d["meta"] = slim
    keep = (imu["stamps"] >= time[0] - 0.2) & (imu["stamps"] <= time[-1] + 0.2)
    np.savez_compressed(
        "inputs/" + name,
        **{k: v[ok] for k, v in d.items()},
        K=imu["K"],
        T=imu["T"],
        time=time,
        stamps=imu["stamps"][keep],
        rates=imu["rates"][keep],
        offset=1.5,
        fxB=imu["fb"],
        gt=gt[(gt[:, 0] >= time[0] - 0.3) & (gt[:, 0] <= time[-1] + 0.3)],
    )
    task(f"{name}:{start - 34}:{length}")
