from pathlib import Path
import cv2, numpy as np, zipfile

ROOT = Path("../vio-3d-20261214/overnight/bundle-check")
STRIDE = {"rosario": 1, "park": 8, "garden": 8, "terra": 4}
ZIPS = {
    "rosario": "overnight/rosario_pairs",
    "terra": "overnight/four_rows",
    "park": "park_images",
    "garden": "garden_images",
}
if __name__ == "__main__":
    for spec in Path("clips.txt").read_text().split():
        n, start, count = spec.split(":")
        folder = Path("frames") / n
        folder.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(ROOT / (ZIPS[n] + ".zip")) as z:
            for i in range(int(count)):
                ix = int(start) + STRIDE[n] * i
                for side, path in enumerate(
                    (
                        [f"l{ix}.png", f"r{ix}.png"]
                        if n == "rosario"
                        else [f"{ix}.jpg", f"{ix}.png"]
                    )
                ):
                    img = cv2.imdecode(np.frombuffer(z.read(path), "B"), -1)
                    if img.ndim == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    assert cv2.imwrite(
                        str(folder / f"{int(start) + i:05d}-{side}.png"), img
                    )
