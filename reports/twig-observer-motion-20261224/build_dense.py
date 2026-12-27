from pathlib import Path
import cv2, json, zipfile, numpy as np
from rosario import Stereo
from tools.native_joint.depth_motion import cloud, candidates
from tools.native_joint.motion_bias import integrate
from concurrent.futures import ProcessPoolExecutor

cv2.setNumThreads(1)
root = Path("../vio-3d-20261214/overnight/bundle-check/overnight")


def build(span):
    lo, hi = span
    a = np.load("../twig-directional-20261223/data/rosario.npz")
    t = a["main_native"][:, 0]
    V = integrate(t, a["stamps"], a["rates"]).as_matrix() @ a["T"][:3, :3]
    R = V[:-1].transpose(0, 2, 1) @ V[1:]
    with zipfile.ZipFile(root / "rosario_dense.zip") as z:
        stereo = Stereo(a["K"], json.loads(z.read("metadata.json")), (376, 672))
    banks = []
    with zipfile.ZipFile(root / "rosario_pairs.zip") as z:
        print(lo, hi, flush=True)
        for i in range(lo, hi + 1):
            left, right = [
                cv2.imdecode(np.frombuffer(z.read(f"{side}{i}.png"), "B"), 0)
                for side in "lr"
            ]
            dep = stereo.compute(left, right)[::3, ::3]
            cur = cloud(left, dep, a["K"])
            if i > lo:
                banks.append(candidates(prev, cur, R[i - 1]))
            prev = cur
    return banks


if __name__ == "__main__":
    n = len(np.load("../twig-directional-20261223/data/rosario.npz")["main_native"]) - 1
    with ProcessPoolExecutor(3) as pool:
        out = np.array(
            sum(pool.map(build, [(i, min(i + 50, n)) for i in range(0, n, 50)]), [])
        )
    np.save("dense.npy", out)
    print(out.shape)
