from replay import *
from augmented import augmented
from tools.native_joint.short_scale import measure
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
from ape_metric import pairs, norm
import hashlib

NAMES = ["rosario", "park", "garden"]
MODES = ["base", "cal", "raw"]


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
    with np.load("data/" + n + ".npz") as a:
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


def run(x, obs, tuning, updates, mode, limit=None):
    cv2.setRNGSeed(0)
    s = streaming.PoseStream(
        x["T"], x["K"], x["stamps"], x["rates"], x["acc"], tuning=tuning
    )

    s.course._observe = lambda native, image: updates.get(native[0])
    y = []
    counts = []
    orig = joint_packet._solve
    audit = hashlib.sha256()

    def solve(packet, gyro, rows, *a, **kw):
        counts.append(len(rows))
        audit.update(rows.tobytes())
        if mode == "base":
            return orig(packet, gyro, rows, *a, **kw)
        return augmented(x[mode][i - 2 : i], packet, gyro, rows, *a, **kw)

    joint_packet._solve = solve
    try:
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
        used=sum(counts), packets=len(counts), sha=audit.hexdigest()
    )


def task(n):
    x, obs, tuning, updates = get(n)
    out = []
    fb = 41.4640317848221 if n == "rosario" else 17.045672186920026
    t = x["head"][:, 0]
    W = motion_bias.integrate(t, x["stamps"], x["rates"]).as_matrix() @ x["T"][:3, :3]
    R = W[:-1].transpose(0, 2, 1) @ W[1:]
    for method in ("cal", "raw"):
        result = np.zeros((len(R), 2))
        for k, r in obs.items():
            for h in (0, 1):
                sub = r[np.minimum(r[:, 0], r[:, 1]) == h].copy()
                sub[:, :2] -= h
                result[k + h] = measure(sub, x["K"], fb, R[k + h], method == "cal")
        x[method] = result
        np.save("paths/" + n + "_" + method + "_anchors", result)
    for mode in MODES:
        p, counts = run(x, obs, tuning, updates, mode)
        if mode == "base":
            np.testing.assert_allclose(p, x["live"], rtol=0.0, atol=1.0e-6)
        r = score(x, p)
        k, e = independent(x, p)
        assert k == r["paired"] and abs(e - r["ape"]) < 1.0e-6
        print(n, mode, round(e, 5), counts["used"], counts["sha"][:7], flush=True)
        out.append(dict(route=n, mode=mode, **r, **scale(x, p), **counts))
        np.save("paths/" + n + "_" + mode, p)
        save("paths/" + n, out)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        save("observer", sum(pool.map(task, NAMES), []))
