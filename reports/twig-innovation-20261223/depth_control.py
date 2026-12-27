"""Privileged poses are an evaluation-only control. No outputs enter training or BA."""

from scipy.spatial.transform import Rotation, Slerp

from evaluate import save
from innovation import NAMES, dot, norm, np, project, update


def compare(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    q = dict(np.load("features/" + n + "_robust.npz"))
    ref = dict(np.load("inputs/" + n + "_ref.npz"))
    # Same cohort (survivors to age 7) for all measurements, including age 1.
    pid = q["pid"][(q["age"] == 7) & np.isfinite(q["refdisp"])]
    assert len(set(pid)) == len(pid)
    index = np.full((len(a["source"]), 4), -1)
    index[q["pid"], q["age"] // 2] = np.arange(len(q["pid"]))
    assert (index[pid] >= 0).all()
    gt = ref["gt"]
    time = a["time"]
    body = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:]))(time)
    cam = body * Rotation.from_matrix(a["T"][:3, :3])
    pos = np.column_stack(
        [np.interp(time, gt[:, 0], col) for col in gt[:, 1:4].T]
    ) + body.apply(a["T"][:3, 3])
    f = np.diag(a["K"])[:2]
    c = a["K"][:2, 2]
    i = a["source"][pid]
    refd = ref["lidar"][pid] * float(a["fxB"])
    d0 = a["disparity"][pid]
    rays = np.c_[(a["uv"][pid] - c) / f, np.ones(len(pid))]
    states = {"online": d0, "reference_motion": d0}
    precision = np.full(len(pid), 4.0)
    rows = []

    def record(age, mode, d, old):
        error = 100 * abs(refd / d - 1)
        orig = 100 * abs(refd / old - 1)
        rows.append(
            dict(
                route=n,
                age=age,
                model=mode,
                n=len(d),
                median=np.median(error),
                mean=error.mean(),
                p90=np.percentile(error, 90),
                wins=int((error < orig).sum()),
                improved=np.mean(error < orig),
                bias_px=np.median(d - refd),
                mad_px=np.median(abs(d - refd)),
            )
        )

    record(0, "birth", d0, d0)
    for k in range(4):
        age = k * 2 + 1
        j = i + age
        x = (cam[j].inv() * cam[i]).apply(rays)
        v = cam[j].inv().apply(pos[i] - pos[j]) / float(a["fxB"])
        d = states["reference_motion"]
        xy, J, z = project(x, v, d, f, c)
        e = a["ct"][pid, k] - xy
        length = norm(J)
        u = J / np.maximum(length[:, None], 1.0e-10)
        after, pr = update(
            d, precision, dot(e, u), dot(e, u[:, ::-1] * [1, -1]), length, True
        )
        sane = (z > 0.15) & (project(x, v, after, f, c)[2] > 0.15) & (length > 1e-4)
        after = np.where(sane, after, d)
        precision = np.where(sane, pr, precision)
        ix = index[pid, k]
        np.testing.assert_array_equal(q["old"][ix], states["online"])
        for mode, estimate in [("online", q["after"][ix]), ("reference_motion", after)]:
            record(age, mode, estimate, states[mode])
            states[mode] = estimate
    return rows


if __name__ == "__main__":
    rows = sum([compare(n) for n in NAMES], [])
    save("depth_control", rows)
    for names in [NAMES[:4], NAMES[4:]]:
        for model in ["birth", "online", "reference_motion"]:
            for age in [0] if model == "birth" else [1, 3, 5, 7]:
                r = [
                    v
                    for v in rows
                    if v["route"] in names and v["model"] == model and v["age"] == age
                ]
                print(
                    names[0],
                    model,
                    age,
                    sum(v["n"] for v in r),
                    np.round([v["median"] for v in r], 2),
                    np.round(
                        [
                            np.mean([v[k] for v in r])
                            for k in [
                                "median",
                                "mean",
                                "p90",
                                "improved",
                                "bias_px",
                                "mad_px",
                            ]
                        ],
                        3,
                    ),
                )
