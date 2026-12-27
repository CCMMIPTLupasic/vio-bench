"""Rebuild transfer banks from the previous report's raw frames."""

from freeze import Stereo, ROOT
from pathlib import Path
import cv2, json, zipfile, numpy as np
from tools.native_joint.depth_motion import cloud, candidates
from tools.native_joint.motion_bias import integrate
from concurrent.futures import ProcessPoolExecutor


def build(name):
    dataset, off = name.split("-")
    a = np.load("inputs/" + name + ".npz")
    V = integrate(a["time"], a["stamps"], a["rates"]).as_matrix() @ a["T"][:3, :3]
    R = V[:-1].transpose(0, 2, 1) @ V[1:]
    if dataset == "rosario":
        with zipfile.ZipFile(ROOT / "overnight/rosario_dense.zip") as z:
            stereo = Stereo(a["K"], json.loads(z.read("metadata.json")), (376, 672))
    banks = []
    for i in range(len(V)):
        left, right = [
            cv2.imread(
                f"../twig-main-scale-20261223/frames/{dataset}/{i + int(off):05d}-{side}.png",
                -1,
            )
            for side in range(2)
        ]
        dep = (
            stereo.compute(left, right)[::3, ::3]
            if dataset == "rosario"
            else right / 4000.0
        )
        cur = cloud(left, dep, a["K"])
        if i:
            banks.append(candidates(prev, cur, R[i - 1]))
        prev = cur
    np.save("inputs/" + name + ".npy", banks)
    print(name, len(banks), np.median(np.max(np.array(banks)[:, :, 3], 1)), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                build,
                [
                    p.stem
                    for p in Path("inputs").glob("*.npz")
                    if not p.stem.startswith("terra")
                ],
            )
        )
