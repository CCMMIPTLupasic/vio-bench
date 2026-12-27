"""Verify the frozen stereo PNG sequences or recover only missing files from M3ED."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np

def restore(name, download):
    path = Path("frames") / name
    frozen = Path(name + "-input.json")
    meta = json.loads((frozen if frozen.exists() else path / "metadata.json").read_text())
    total = int(meta["n"])
    images = [[path / f"{i:05d}-{side}.png" for i in range(total)] for side in range(2)]
    missing = sum(not f.is_file() for batch in images for f in batch)
    if missing and not download:
        raise FileNotFoundError(f"{name}: {missing} missing camera images. Use --download to recover them.")
    if missing:
        import os
        from tempfile import TemporaryDirectory
        import fetch, holdout_fetch, tree_fetch, spot_fetch, fresh_fetch
        source = path.resolve()
        root = Path.cwd()
        with TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)
            out = work / path
            out.mkdir(parents=True)
            if frozen.exists():
                (work / frozen).write_bytes(frozen.read_bytes())
            for batch in images:
                for file in batch:
                    if file.exists():
                        (work / file).write_bytes(file.read_bytes())
            try:
                os.chdir(work)
                if frozen.exists():
                    fetch.get(name)
                elif name == "m3ed":
                    tree_fetch.get_more(name)
                elif name in ("long", "penno"):
                    holdout_fetch.get_more(name)
                else:
                    fresh_fetch.get_more(name)
            finally:
                os.chdir(root)
            if not frozen.exists():
                rebuilt = json.loads((out / "metadata.json").read_text())
                assert rebuilt == meta
            with np.load(out / "imu.npz") as recovered, np.load(source / "imu.npz") as reference:
                for k in reference.files:
                    np.testing.assert_allclose(recovered[k], reference[k], atol=1e-8, rtol=1e-10)
            verify([[work / file for file in batch] for batch in images], meta)
            for batch in images:
                for file in batch:
                    if not file.exists():
                        (work / file).replace(file)
    verify(images, meta)
    print(name, total, "stereo pairs verified", flush=True)

def verify(images, meta):
    for side, batch in enumerate(images):
        digest = hashlib.sha256()
        for file in batch:
            digest.update(file.read_bytes())
        assert digest.hexdigest() == meta["cam_hashes"][side], batch[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("routes", nargs="*")
    args = parser.parse_args()
    routes = sorted(f.name for f in Path("frames").iterdir() if f.is_dir())
    for name in args.routes or routes:
        if name not in routes:
            parser.error("Unknown record " + name)
        restore(name, args.download)
