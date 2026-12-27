"""Queries on a different FoMo season with the same camera model."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.fusion import qualified
from tools.route_map.localizer import Localizer, row


def run(name, query):
    model = Localizer(name + "_portable.npz")
    z = np.load(query + "_cam.npz")
    np.testing.assert_allclose(z["K"], model.K)
    np.testing.assert_allclose(z["T"], model.T)
    with ZipFile(query + "_images.zip") as a:
        results = []
        data = np.load(query + ".npz")
        for j, (i, t) in enumerate(zip(data["ids"], data["ns"])):
            gray = cv2.imdecode(np.frombuffer(a.read(str(i) + ".jpg"), "B"), 0)
            results.append(row(j, i, t * 1e-9, model.locate(gray, j + 1000)))
    np.save(name + "_to_" + query + ".npy", np.asarray(results))
    return dict(queries=len(results), accepted=int(sum(map(qualified, results))))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = {
        name: run(name, q) for name, q in [("summer", "winter"), ("winter", "summer")]
    }
    print(results)
    Path("seasons.json").write_text(json.dumps(results, indent=2))
