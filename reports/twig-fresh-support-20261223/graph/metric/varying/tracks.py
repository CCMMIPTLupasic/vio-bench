from pathlib import Path
import numpy as np
import sys, os, cv2

BASE = Path(__file__).resolve().parents[4]
os.environ.update(
    FRAMES=str(BASE / "twig-scale-night-20261221/frames"),
    LAST=str(BASE / "twig-ct3-transfer-20261222"),
    RAW=str(BASE / "twig-field-20261223"),
)
sys.path.insert(0, str(BASE / "twig-temporal-split-20261223"))
import extract

Path("inputs").mkdir(exist_ok=True)
n = "m3ed"
path = Path("inputs/m3ed.npz")
if not path.exists():
    extract.extract(n, 0, 993)
a = np.load(path)
assert float(a["offset"]) == 1.5
st = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=200,
    P2=800,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    disp12MaxDiff=1,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
)
p = a["points"]
o = a["obs"]
d = np.zeros(len(o))
for i in range(0, len(a["time"]), 2):
    I = [
        cv2.imread(str(Path(os.environ["FRAMES"]) / n / f"{i:05d}-{k}.png"), 0)
        for k in (0, 1)
    ]
    D = st.compute(*I) / 16.0
    det = p[p[:, 0] == i]
    x, y = det[:, 1:3].astype(int).T
    z = D[y, x]
    np.testing.assert_allclose(
        np.where(z > 0.5, z + 1.5, 0), det[:, 3] * float(a["fxB"]), atol=1.0e-5
    )
    l, r = np.searchsorted(o[:, 1], [i, i + 1])
    x, y = np.rint(o[l:r, 2:4]).astype(int).T
    z = D[y, x]
    d[l:r] = np.where(z > 0.5, z + 1.5, 0.0)
np.savez_compressed("inputs/stereo.npz", d=d)
print("repeated", sum(d > 0))
