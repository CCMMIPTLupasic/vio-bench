"""Transfer structural tests to the same camera convention on every archive."""

import json
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.mapper import frames_to_camera
from tools.route_map.night.fields import point_cloud, rolling
from tools.route_map.night.row_prior import adjust
from tools.route_map.night.scoring import Scores
from tools.route_map.night.terra import P
from tools.route_map.verify import NAMES


def cam(tr, T):
    R, x = frames_to_camera(tr, T)
    return np.c_[tr[:, 0], x, Rotation.from_matrix(R).as_quat()]


def body(tr, T):
    r = Rotation.from_quat(tr[:, 4:8]) * Rotation.from_matrix(T[:3, :3]).inv()
    return np.c_[tr[:, 0], tr[:, 1:4] - r.apply(T[:3, 3]), r.as_quat()]


def load(n):
    tr = np.loadtxt(n + "_balancedpace.txt")[:, :8]
    z = np.load(n + "_cam.npz")
    offset = z["ids"][0]
    ids = np.load(n + ".npz")["ids"] - offset
    ids = ids[ids < len(tr)]
    return cam(tr, z["T"]), ids, z["K"], z["T"], offset


def get(n, ids, offset):
    with ZipFile(n + "_images.zip") as f:

        def read(i, s):
            return cv2.imdecode(np.frombuffer(f.read(str(i + offset) + s), "B"), -1)

        return [(read(i, ".jpg"), read(i, ".png")) for i in ids]


def run(n):
    tr, ids, K, T, offset = load(n)
    scores = Scores(n)
    frames = get(n, ids, offset)
    result = {"base": scores(scores.tr)}
    pts = [point_cloud(d, K) for _, d in frames]
    features = rolling(tr, ids, pts, 5)
    np.savez(P / (n + "_field.npz"), ids=ids, values=features)
    for mode in ("path", "gate", "cloud"):
        t, c, use = adjust(tr, ids, features, mode)
        out = body(t, T)
        if not len(use):
            out = scores.tr.copy()
        result[mode] = dict(
            **scores(out),
            updates=len(use),
            max_angle=float(np.max(np.linalg.norm(c, axis=1)) * 180 / np.pi),
        )
    print(
        n,
        [(k, round(v["ape"], 3), v.get("updates")) for k, v in result.items()],
        flush=True,
    )
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = {n: run(n) for n in NAMES}
    (P / "transfer.json").write_text(json.dumps(results, indent=2))
