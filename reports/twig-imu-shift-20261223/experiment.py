from replay import *

from concurrent.futures import ProcessPoolExecutor
import hashlib

FB = {
    "m3ed": 63.45581447888104,
    "summer": 29.44903153350192,
    "winter": 29.44903153350192,
    "rosario": 41.4640317848221,
}
ROUTES = [
    "m3ed",
    "klt-ponds",
    "klt-long",
    "klt-sand",
    "klt-m3ed",
    "klt-spot_easy",
    "klt-spot_hard",
]
BANK = {"ref": 0.0, "neg": -0.25, "pos": 0.25, "low": -0.5, "high": 0.5}
MODES = ["base", *BANK]


class Audit:
    def __init__(self):
        self.rows = []
        self.digest = hashlib.sha256()

    def __call__(self, p, rows, keep, z):
        self.digest.update(np.float64(p[0, 0]).tobytes())
        self.digest.update(z[:, :7].copy().tobytes())
        self.rows.append([len(rows), sum(keep), len(z), sum(z[:, 9] > 0)])

    def stats(self):
        n, k, z, l = np.sum(self.rows, axis=0)
        return dict(
            packets=len(self.rows),
            available=n,
            selected=k,
            used=z,
            mean=z / len(self.rows),
            coverage=l / z,
            checksum=self.digest.hexdigest(),
        )


def inputs(n):
    klt = n.startswith("klt-")
    with np.load("data/" + n + ".npz") as a:
        x = {k: a[k] for k in ("T", "K", "stamps", "rates", "acc", "gt", "live")}
        src = a["obs"]
        if klt:
            x.update(init=a["init"], bias=a["bias"], lever=np.zeros(3))
            keys = 2 * np.arange(len(a["cut"]))
            cut = np.r_[0, a["cut"]]
            fb = float(a["fb"])
        else:
            x.update({k[5:]: a[k] for k in a.files if k.startswith("main_")})
            x["lever"] = a["lever"]
            keys = a["keys"]
            cut = a["cuts"]
            fb = FB.get(n, None)
    sig = 0.5 / fb if fb else None
    local = np.load("features/" + n + ".npy", mmap_mode="r")

    delta = np.load("offsets/" + n + ".npy", mmap_mode="r")

    def obs(key, shift, uniform=False):
        i, j = bounds[key]
        r = src[i:j]
        sd = np.full(len(r), sig) if fb else 0.02 * r[:, 6]
        point = delta[i:j, 0] / fb
        correction = (delta[i:j, 0] + shift) / fb
        if uniform:
            # Uniform length correction instead of a common disparity shift.
            correction = (r[:, 6] + point) / (1 - 0.11 * shift) - r[:, 6]
        return np.column_stack([r, local[i:j], sd, correction]).astype(float)

    bounds = {k: (i, j) for k, i, j in zip(keys, cut[:-1], cut[1:])}
    return x, obs


def task(args):
    n, modes, tag = args
    klt = n.startswith("klt-")
    a, obs = inputs(n)
    poses = a["init"] if klt else a["native"]
    tuning = streaming.StreamTuning(**run_online.stream_tuning("balanced-observer"))
    updates = {}
    if klt:
        updates = {
            poses[i, 0]: b.copy()
            for i, b in enumerate(a["bias"])
            if i > 0 and np.any(b != a["bias"][i - 1])
        }
    else:
        for end, m in a["edges"][tuning.bias_warmup - 1 :: 10]:
            if m >= 10:
                b = a["pairs"][:m]
                updates[poses[end, 0]] = motion_bias.fit_bias(b[:, 0], b[:, 1:])
    result = []
    for mode in modes:
        cv2.setRNGSeed(0)
        stream = streaming.PoseStream(
            a["T"], a["K"], a["stamps"], a["rates"], a["acc"], tuning=tuning
        )
        stream.course._observe = lambda native, image: updates.get(native[0])
        y = []
        audit = Audit()
        stream.window.record = []
        online = mode.startswith("live")
        if online:
            from online import create

            stream.window.record = create(mode)
            extra = {"live_neg": -0.25, "live_pos": 0.25}.get(mode, 0.0)
        elif mode in BANK or mode == "base":
            shift = np.full(len(poses) // 2, BANK.get(mode, 0.0))
        else:
            shift = np.load("logs/" + n + "-" + mode + ".npy")
        for i, x in enumerate(poses):
            if not klt and x[0] > a["at"][-1]:
                break
            if i == 1:
                if mode != "base":
                    stream.joint.channel = 14
                    key = "m3ed" if n == "klt-m3ed" else n
                    with np.load("models/" + key + ".npz") as model:
                        assert n not in model["train"] and key not in model["train"]
                        stream.joint.likelihood = (
                            "pair_cross",
                            model["centre"],
                            np.load("models/" + key + "-var.npy"),
                        )
                stream.joint.audit = audit
            y.extend(
                stream.push(
                    x,
                    x if klt else a["projected"][i],
                    None,
                    lambda: obs(
                        i - 2,
                        stream.window.record.mu + extra
                        if online
                        else shift[(i - 2) // 2],
                        mode.startswith("live_uniform"),
                    ),
                )
            )
        p = np.array(y) if klt else publish(a, np.array(y))
        if mode == "base":
            np.testing.assert_allclose(p, a["live"], rtol=0.0, atol=1.0e-6)
        if mode in BANK:
            np.save("logs/" + n + "-" + mode, np.array(stream.window.record))
        if online:
            np.save("logs/" + n + "-" + mode, np.array(stream.window.record.trace))
        r = score(a, p)
        cnt, v = independent(a, p)
        assert cnt == r["paired"] and abs(r["ape"] - v) < 1.0e-6
        np.savez_compressed(
            "ct/" + n + "-" + ("direct_" if tag.startswith("direct-") else "") + mode,
            path=p,
        )
        record = dict(route=n, model=mode, **r, **audit.stats())
        result.append(record)
        print(
            n,
            mode,
            round(r["ape"], 5),
            round(record["mean"], 1),
            record["checksum"][:6],
            flush=True,
        )
        save("ct/" + n + "-" + tag, result)
    return result


def save(name, rows):
    with open(name + ".csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    Path("ct").mkdir(exist_ok=True)
    tag = sys.argv[1] if len(sys.argv) > 1 else "results"
    modes = sys.argv[2:] or MODES
    routes = os.environ.get("ROUTES", ",".join(ROUTES)).split(",")
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(task, [(n, modes, tag) for n in routes]), [])
    save(tag, rows)
