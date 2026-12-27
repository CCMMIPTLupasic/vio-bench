from common import *
from tools.native_joint import joint_packet as jp
from ape_metric import independent


cases = (
    "B0 H J0 K0 Kall Kzero S0 R0 SR0 F11 F10 F01 F00 M D L Med12 Med3 Gpacket".split()
)
original = jp.JointStepper.step
solve = jp._solve
prior = vw._prior
reference = {
    (r["route"], r["tag"]): r
    for r in csv.DictReader((root / "results.csv").read_text().splitlines())
}


def write(path, rows):
    with open(path, "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def course_updates(a):
    code = (
        inspect.getsource(fit_bias)
        .replace("X@z", "np.einsum('ij,j->i',X,z)")
        .replace("X.T @ (w[:, None]*X)", "np.einsum('ij,ik,i->jk',X,X,w)")
        .replace("X.T @ (w*yi)", "np.einsum('ij,i,i->j',X,w,yi)")
    )
    ns = {"np": np}
    exec(code, ns)
    updates = {}
    for end, n in a["edges"][
        lock["parameters"]["stream_tuning"]["bias_warmup"] - 1 :: 10
    ]:
        if n >= 10:
            b = a["pairs"][:n]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                value = fit_bias(b[:, 0], b[:, 1:])
            with np.errstate(all="raise"):
                alt = ns["fit_bias"](b[:, 0], b[:, 1:])
            np.testing.assert_allclose(value, alt, rtol=0, atol=1.0e-10)
            updates[a["native"][end, 0]] = value
    return updates


def restricted(tag):
    # Refit the active subspace in every IRLS iteration, not after convergence.
    code = inspect.getsource(solve)
    if tag == "Gpacket":
        needle = "    G = G.reshape(-1, 10)/noise.gyro"
        assert code.count(needle) == 1
        ns = vars(jp).copy()
        exec(code.replace(needle, needle + "\n    G.fill(0.)"), ns)
        return ns["_solve"]
    old = (
        "        x = np.linalg.solve(normal, rhs - np.einsum('ik,k->i', ht, r.ravel()))"
    )
    assert code.count(old) == 1
    change = """        b=rhs-np.einsum('ik,k->i',ht,r.ravel())
        x[free]=np.linalg.solve(normal[free,free],b[free])
        normal[locked,:]=0.
        normal[:,locked]=0.
        normal[locked,locked]=np.eye(len(x[locked]))"""
    ns = vars(jp).copy()
    ns.update(
        free=slice(9, 10) if tag == "F10" else slice(0, 9),
        locked=slice(0, 9) if tag == "F10" else slice(9, 10),
    )
    exec(code.replace(old, change), ns)
    return ns["_solve"]


def fixed_prior(C, gain):
    return prior(None, 1.0) if C is None else np.diag([13.0e-6] * 3 + [0.03**2])


def replay(a, updates, tag, limit=None):
    if tag == "H":
        return a["head"].copy(), {}
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    tuning = StreamTuning(**lock["parameters"]["stream_tuning"])
    s = PoseStream(a["T"], a["K"], a["stamps"], a["rates"], a["acc"], tuning=tuning)
    if tag == "Kall":
        updates = {}
    if tag == "Kzero":
        updates = {t: np.zeros_like(v) for t, v in updates.items()}
    s.course._observe = lambda native, image: updates.get(native[0])
    has_packets = tag not in ("K0", "Kzero", "Kall")
    fit = restricted(tag) if tag in ("F10", "F01", "Gpacket") else solve
    h = hashlib.sha256()
    count = good = interpolated = 0
    seed = 1.0
    distance = adjusted = 5.0

    def audited(packet, gyro, rows, K, T, gain, *args, **kwargs):
        nonlocal seed
        seed = gain
        h.update(rows.tobytes())
        if tag in ("Med3", "Med12"):
            # Skip all IRLS iterations. The identity only marks availability
            # for the fixed-prior adapter. Never interpret it as covariance.
            kwargs["normal_out"][:] = np.eye(10)
            return np.zeros(10)
        if tag == "F01":
            gain = 1.0
        return fit(packet, gyro, rows, K, T, gain, *args, **kwargs)

    def step(state, packet, gyro, rows):
        nonlocal count, good, interpolated, seed, distance, adjusted
        seed = 1.0
        drift = state.offset / state.distance
        position = state.position.copy()
        incoming = state.start.copy()
        new, stats = original(state, packet, gyro, None if tag == "J0" else rows)
        if tag == "Med12":
            state.covariance = None
        count += 1
        good += int(state.covariance is not None)
        interpolated += int(stats[0])
        if tag in ("M", "D", "L"):
            # Preserve the full stepper's rotations, continuation state and
            # uncertainty data. Only the emitted body displacement changes.
            reference = jp.bridge(packet, gyro) if stats[0] else packet
            length = np.linalg.norm(np.diff(reference[:, 1:4], axis=0), axis=1).sum()
            value = {
                "M": seed,
                "D": stats[1] * np.exp(drift)
                if stats[2] >= state.noise.min_tracks
                else 1.0,
                "L": adjusted / distance,
            }[tag]
            adjusted += length * stats[1]
            distance += length
            new[:, 1:4] = position + (new[:, 1:4] - position) * value / stats[1]
            state.position = new[-1, 1:4].copy()
            return new, stats
        if tag not in ("S0", "R0", "SR0", "F00", "F01"):
            return new, stats
        p = jp.bridge(packet, gyro) if stats[0] else packet
        displacement = np.diff(p[:, 1:4], axis=0)
        if tag in ("R0", "SR0", "F00"):
            new[:, 4:] = p[1:, 4:]
        else:
            rot = (
                Rotation.from_quat(new[:, 4:]) * Rotation.from_quat(p[1:, 4:]).inv()
            ).as_rotvec()
            d = np.vstack((incoming, rot))
            displacement = Rotation.from_rotvec(0.5 * (d[:-1] + d[1:])).apply(
                displacement
            )
        if tag == "R0":
            displacement *= stats[1]
        new[:, 1:4] = position + np.cumsum(displacement, axis=0)
        state.position = new[-1, 1:4].copy()
        return new, stats

    y = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(jp.JointStepper, "step", step))
        stack.enter_context(patch.object(jp, "_solve", audited))
        if tag == "F01":
            stack.enter_context(patch.object(jp, "_weighted_median", lambda *args: 1.0))
        if tag.startswith("F") or tag == "Med3":
            stack.enter_context(patch.object(vw, "_prior", fixed_prior))
        for i, x in enumerate(a["native"][:limit]):
            if x[0] > a["at"][-1]:
                break
            y.extend(
                s.push(
                    x,
                    a["projected"][i],
                    None,
                    lambda: a["obs"][i - 2].astype(float) if has_packets else None,
                )
            )
    result = publish(a, np.asarray(y))
    return result, dict(
        packets=count,
        solved=good,
        bridge=interpolated,
        bias_updates=s.course.count,
        support=h.hexdigest(),
    )


def metric(a, p):
    r = score(a, p)
    k, e = independent(a, p)
    assert r["paired"] == k and abs(e - r["ape"]) < 1.0e-6
    j, i = pairs(p[:, 0], a["gt"])
    gt = a["gt"][i, 1:4]
    xyz = p[j, 1:4] + Rotation.from_quat(p[j, 4:8]).apply(a["lever"])
    t = p[j, 0] - p[j[0], 0]
    for h in (2, 10):
        k = t.searchsorted(t + h)
        s = np.flatnonzero(k < len(t))
        s = s[t[k[s]] - t[s] < h + 0.3]
        d = norm(gt[k[s]] - gt[s])
        v = norm(xyz[k[s]] - xyz[s])
        ok = d > 0.5
        assert ok.sum() == r[f"n{h}"]
        r[f"scale{h}"] = 100.0 * np.sqrt(np.mean((v[ok] / d[ok] - 1) ** 2))
    return r


def run(n):
    a = read(n)
    evaldata = {k: a.pop(k) for k in ("gt", "lever", "live")}
    updates = course_updates(a)
    rows = []
    for tag in cases:
        p, counters = replay(a, updates, tag)
        r = metric(evaldata, p)
        if tag == "B0":
            validate(p, evaldata["live"])
            validate(p, np.load(root / "baseline" / (n + "-B0.npy")))
            baseline = r["ape"]
            assert abs(baseline - float(reference[n, "B0"]["ape"])) < 1e-8
        if tag not in ("B0", "H", "K0", "Kall", "Kzero", "J0"):
            assert counters["support"] == rows[0]["support"]
        if tag in ("S0", "R0", "SR0", "F00", "F11", "M", "D", "L"):
            assert counters == {k: rows[0][k] for k in counters}
        rows.append(
            dict(route=n, tag=tag, **r, pct=100 * (r["ape"] / baseline - 1), **counters)
        )
        print(n, tag, round(r["ape"], 5), round(rows[-1]["pct"], 1), flush=True)
        np.save(out / (n + "-" + tag + ".npy"), p)
        write(out / (n + ".csv"), rows)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        write(
            root / "metrics.csv",
            sum(
                pool.map(
                    run,
                    sys.argv[1:]
                    or ["garden", "park", "rosario", "winter", "summer", "m3ed"],
                ),
                [],
            ),
        )
