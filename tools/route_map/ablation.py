"""Compare identical JPEG query images, retrieval and descriptors with different map depths."""

import json
import zipfile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align
from tools.route_map.features import match
from tools.route_map.fusion import fuse, qualified
from tools.route_map.localizer import Localizer, root, row
from tools.route_map.mapper import frames_to_camera, word_ids
from tools.route_map.reconstruct import landmark_map, query
from tools.route_map.run import inputs
from tools.route_map.score import metrics
from tools.route_map.verify import slides


def run(name):
    model = Localizer(name + "_portable.npz")
    K, T, tr, ts, idx, _, _ = inputs(name)
    m = len(model.C)
    R, C = frames_to_camera(tr[idx[:m]], T)
    feat = np.load(name + "_sift.npz")
    depths = np.load(name + "_map.npz")["depth"]
    cuts = feat["cuts"][1:m]
    uv = np.split(feat["rows"][: len(depths)], cuts)
    depth = np.split(depths, cuts)
    variants = {
        k: landmark_map(uv, K, R, C, depth, k)[:2] for k in ("stereo", "tri", "mix")
    }
    archive = zipfile.ZipFile(name + "_images.zip")
    records = {k: [] for k in variants}
    for j in range(m, len(ts)):
        i = idx[j]
        if i >= len(tr) or ts[j] - ts[m - 1] < 15:
            continue
        gray = cv2.imdecode(np.frombuffer(archive.read(str(i) + ".jpg"), "B"), 0)
        _, desc = model.orb.detectAndCompute(gray, None)
        words = np.unique(word_ids(desc))
        scores = np.asarray(model.index[words].T @ model.idf[words]).ravel()
        inds = np.argsort(-scores)[:6]
        keys, d = model.sift.detectAndCompute(gray, None)
        d = root(d)
        u = np.float32([q.pt for q in keys])
        links = [(k, match(d, model.d[k])) for k in inds]
        for mode, (xyz, valid) in variants.items():
            cv2.setRNGSeed(int(j + 1000))
            ans = query(K, T, u, links, xyz, valid, C)
            records[mode].append(row(j, i, ts[j], ans))
    result = {}
    tr, gt, lever, U, b = get_align(name)
    for k, v in records.items():
        rows = np.array(v)
        if k == "mix":
            np.testing.assert_allclose(
                rows, np.load(name + "_replay.npz")["out"], atol=1e-6, equal_nan=True
            )
        poses, epochs = fuse(tr, rows, smooth=True)
        result[k] = dict(
            **metrics(poses, gt, lever, U, b),
            common=slides(name, poses, lever),
            updates=len(epochs),
            found=int(sum(map(qualified, rows))),
        )
        print(name, k, result[k], flush=True)
    np.savez(name + "_modes.npz", **records)
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = {name: run(name) for name in ("park", "garden")}
    with open("comparison.json", "w") as f:
        json.dump(results, f, indent=2)
