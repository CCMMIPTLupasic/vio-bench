from tools.native_joint.depth_motion import forward_seed
from trial import evaluate, integrate_steps, solve
from score import dump
from tools.native_joint.motion_bias import integrate
from mixture import delayed, mixture
from fusion import smooth
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def variants(bank, R, t):
    return dict(
        smooth=smooth(bank, R, t),
        mixture=mixture(bank, R, t),
        delayed=delayed(bank, R, t),
        immediate=delayed(bank, R, t, lag=0, bridge=True),
        bridge=delayed(bank, R, t, bridge=True),
    )


def blend(obs, anchors):
    out = obs.copy()
    for row, length in zip(out, anchors):
        row[:3] = forward_seed(row[:3], length)
    return out


def run(n):
    a = dict(np.load(f"inputs/{n}.npz"))
    gt = a.pop("gt")
    t = a["time"]
    if "visual" in a:
        i = int(n.split("-")[1]) // 4
        bank = np.load("banks.npy")[i : i + len(t) - 1]
        cam = a["visual"]
    else:
        bank = np.load(f"inputs/{n}.npy")
        cam = integrate(t, a["stamps"], a["rates"]).as_matrix() @ a["T"][:3, :3]
    R = cam[:-1].transpose(0, 2, 1) @ cam[1:]
    local = variants(bank, R, t)
    local["guided"] = delayed(bank, R, t, bridge=True, lengths=a["cal"])
    local["now"] = delayed(bank, R, t, lag=0, bridge=True, lengths=a["cal"])
    forward = np.zeros_like(local["guided"])
    forward[:, 2] = a["cal"][:, 0]
    local["forward"] = forward
    local["blend"] = blend(local["immediate"], a["cal"])
    a.update(local)
    rows = []

    def record(mode, p, V, count=0, failed=0):
        rows.append(
            dict(
                name=n, mode=mode, obs=count, failed=failed, **evaluate(gt, t, p, V, a)
            )
        )
        np.savez_compressed(f"paths/{n}_{mode}_transfer", p=p, cam=V)

    for mode, obs in local.items():
        record("direct+" + mode, integrate_steps(cam, obs), cam)
    for mode in (
        "base",
        "base+cal",
        "seedonly+bridge",
        "seed+bridge",
        "seedonlySoft+bridge",
        "seedonly+guided",
        "seedonly+now",
        "seedonly+forward",
        "seedonly+blend",
    ):
        p, V, failed, count = solve(n, a, mode, 2, last=len(t) - 10)
        record(mode, p, V, count, failed)
    print(n, *(round(r["ape"], 3) for r in rows), flush=True)
    return rows


def full():
    s = np.load("stream.npz")
    t, cam = s["time"], s["visual"]
    R = cam[:-1].transpose(0, 2, 1) @ cam[1:]
    obs = variants(np.load("banks.npy"), R, t)
    for lag, key in [(0, "now"), (3, "guided")]:
        obs[key] = delayed(
            np.load("banks.npy"),
            R,
            t,
            lag=lag,
            bridge=True,
            lengths=np.load("anchors.npy"),
        )
    obs["blend"] = blend(obs["immediate"], np.load("anchors.npy"))
    z = np.load("reference.npz")
    gt = z["gt"]
    ok = (t >= gt[0, 0]) & (t <= gt[-1, 0])

    def lengths(p):
        return np.linalg.norm(np.diff(p[ok], axis=0), axis=1)

    l = lengths(np.stack([np.interp(t, gt[:, 0], v) for v in gt[:, 1:].T], 1))
    paths = {k: integrate_steps(cam, a) for k, a in obs.items()}
    paths["archive"] = z["archive"]
    np.savez_compressed("paths/continuous", **paths)
    for mode, p in paths.items():
        row = evaluate(gt, t[ok], p[ok], cam[ok], dict(T=np.eye(4), lever=np.zeros(3)))
        e = lengths(p) - l
        yield dict(
            mode=mode,
            **row,
            distance=lengths(p).sum(),
            ref_distance=l.sum(),
            short=int((e < -0.15).sum()),
            step_mae=np.mean(abs(e)),
            step_p95=np.percentile(abs(e), 95),
        )


if __name__ == "__main__":
    Path("paths").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = sum(
            pool.map(run, sorted(p.stem for p in Path("inputs").glob("*.npz"))), []
        )
    dump("transfer.csv", rows)
    dump("continuous.csv", list(full()))
