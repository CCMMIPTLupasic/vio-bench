from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.native_joint.short_scale import measure


def fit(n):
    x = dict(np.load("short/" + n + ".npz"))
    a = dict(np.load("inputs/" + n + ".npz"))
    rows = x["rows"]
    for cal in [False, True]:
        obs = np.array(
            [
                measure(rows[i:j], a["K"], a["fxB"], R, cal)
                for i, j, R in zip(x["cut"], x["cut"][1:], x["R"])
            ]
        )
        np.save("measurements/" + n + ("_cal" if cal else "_raw"), obs)
    print(n, obs.mean(0), flush=True)


if __name__ == "__main__":
    Path("measurements").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fit, [p.stem for p in Path("short").glob("*.npz")]))
