from replay import *
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
from ape_metric import pairs, norm
import hashlib
from dataclasses import replace

DATA = (
    Path("data") if Path("data").is_dir() else Path("../twig-directional-20261223/data")
)


def save(path, rows):
    with open(path + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def scale(x, p):
    j, i = pairs(p[:, 0], x["gt"])
    gt = x["gt"][i, 1:4]
    q = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(x["lever"])
    t = p[j, 0] - p[j[0], 0]
    k = t.searchsorted(t + 10)
    s = np.flatnonzero(k < len(t))
    s = s[t[k[s]] - t[s] < 10.3]
    d = norm(gt[k[s]] - gt[s])
    a = norm(q[k[s]] - q[s])
    u = d > 0.5
    return dict(
        scale10=100 * np.sqrt(np.mean((a[u] / d[u] - 1) ** 2)),
        signed10=100 * (a[u].sum() / d[u].sum() - 1),
    )


def verified_bias(u, y):
    # Check every original BLAS fit against explicit sums. Some Accelerate
    # configurations flag matmul even when all computed results are finite.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ref = motion_bias.fit_bias(u, y)
    assert np.isfinite(ref).all()
    energy = np.array([(u[u < 0] ** 2).sum(), (u[u > 0] ** 2).sum()])
    balance = 4 * np.prod(energy) / max(energy.sum() ** 2, 1e-20)
    estimates = []
    for v in y.T:
        center = np.median(v)
        scale = max(0.0005, 1.4826 * np.median(abs(v - center)))
        prior = (scale / 0.01) ** 2 / max(balance, 1.0e-8)
        z = np.array([center, 0.0])
        for _ in range(30):
            w = 1 / np.sqrt(1 + ((v - (z[0] + u * z[1])) / scale) ** 2)
            a, b, c = w.sum(), (w * u).sum(), (w * u * u).sum() + prior
            step = np.linalg.solve([[a, b], [b, c]], [(w * v).sum(), (w * v * u).sum()])
            if np.linalg.norm(step - z) < 1.0e-10:
                break
            z = step
        estimates.append(z[0])
    np.testing.assert_allclose(ref, estimates, atol=1.0e-10, rtol=0.0)
    return ref


def get(n):
    with np.load(DATA / (n + ".npz")) as a:
        x = {
            k: a[k] for k in ("T", "K", "stamps", "rates", "acc", "gt", "lever", "live")
        }
        src = a["obs"]
        x.update({k[5:]: a[k] for k in a.files if k.startswith("main_")})
        obs = {
            k: src[i:j].astype(float)
            for k, i, j in zip(a["keys"], a["cuts"][:-1], a["cuts"][1:])
        }
    tuning = streaming.StreamTuning(**run_online.stream_tuning("balanced-observer"))
    updates = {}
    for end, m in x["edges"][tuning.bias_warmup - 1 :: 10]:
        if m >= 10:
            b = x["pairs"][:m]
            updates[x["native"][end, 0]] = verified_bias(b[:, 0], b[:, 1:])
    return x, obs, tuning, updates


FB = {
    "rosario": 41.4640317848221,
    "park": 17.045672186920026,
    "garden": 17.045672186920026,
    "winter": 29.44903153350192,
    "summer": 29.44903153350192,
    "m3ed": 63.455814478881045,
}


def run(x, obs, tuning, updates, n, mode, limit=None):
    mode, _, steps = mode.partition("+")
    tuning = replace(tuning, observer_steps=steps or None)
    cv2.setRNGSeed(0)
    s = streaming.PoseStream(
        x["T"], x["K"], x["stamps"], x["rates"], x["acc"], tuning=tuning
    )
    s.course._observe = lambda native, image: updates.get(native[0])
    if mode != "base":
        s.enable_motion(mode, FB[n])
        if mode.startswith("depth"):
            dense = iter(np.load("dense.npy"))
            s.motion._bank = lambda image, rho, R: None if R is None else next(dense)
    y = []
    counts = []
    orig = joint_packet._solve
    audit = hashlib.sha256()

    def solve(packet, gyro, rows, *a, **kw):
        counts.append(len(rows))
        audit.update(rows.tobytes())
        return orig(packet, gyro, rows, *a, **kw)

    joint_packet._solve = solve
    try:
        start = perf_counter()
        for i, v in enumerate(x["native"][:limit]):
            if v[0] > x["at"][-1]:
                break
            y.extend(s.push(v, x["projected"][i], None, lambda: obs[i - 2]))
    finally:
        joint_packet._solve = orig
    y = np.asarray(y)
    if limit is not None:
        return y
    return publish(x, y), dict(
        used=sum(counts),
        packets=len(counts),
        sha=audit.hexdigest(),
        motion_pairs=s.motion.usable if s.motion is not None else 0,
        ms=(perf_counter() - start) * 1000 / (i + 1),
    )


def task(n):
    x, obs, tuning, updates = get(n)
    out = []
    modes = [
        "base",
        "layers",
        "layers+split",
        "layers+vector",
        "base+vector",
        "base+split",
    ]
    if n == "rosario":
        modes += [
            "depth",
            "depth+split",
            "depth+vector",
            "depth-mean",
            "depth-mean+vector",
        ]
    prior = {
        row["mode"]: row
        for row in csv.DictReader(Path("prior.csv").read_text().splitlines())
        if row["route"] == n
    }
    for mode in modes:
        p, counts = run(x, obs, tuning, updates, n, mode)
        if mode == "base":
            np.testing.assert_allclose(p, x["live"], atol=1.0e-6, rtol=0.0)
        else:
            assert counts["sha"] == out[0]["sha"]
        r = score(x, p)
        if mode in prior:
            np.testing.assert_allclose(
                r["ape"], float(prior[mode]["ape"]), atol=1.0e-10, rtol=0.0
            )
        k, e = independent(x, p)
        assert k == r["paired"] and abs(e - r["ape"]) < 1.0e-6
        out.append(dict(route=n, mode=mode, **r, **scale(x, p), **counts))
        print(
            n,
            mode,
            round(e, 6),
            round(out[-1]["scale10"], 4),
            counts["motion_pairs"],
            round(counts["ms"], 2),
            flush=True,
        )
        np.save("paths/" + n + "_" + mode, p)
        save("paths/" + n, out)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        save(
            "metrics",
            sum(
                pool.map(
                    task,
                    sys.argv[1:]
                    or ["park", "garden", "rosario", "m3ed", "winter", "summer"],
                ),
                [],
            ),
        )
