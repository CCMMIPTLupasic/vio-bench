import numpy as np
from pipeline import NAMES, save
import csv

with open("blend.csv") as f:
    rows = list(csv.DictReader(f))
with open("blend_windows.csv") as f:
    cases = list(csv.DictReader(f))
out = []
for d in rows:
    if d["scene"] != "winter":
        continue
    key = {k: d[k] for k in ["prior", "alpha", "fixed", "init"]}
    for n in NAMES:
        r = next(
            r
            for r in rows
            if r["scene"] == n
            and all(r[k] == d[k] for k in ["prior", "alpha", "fixed", "init"])
        )
        key[n] = round(float(r["mae_mm"]), 3)
        key[n + "_gross"] = r["gross"]
    for shadow in ["True", "False"]:
        for tag in ["ct", "joint"]:
            xs = [
                float(r["mm"])
                for r in cases
                if r["tracks"] == tag
                and r["shadow"] == shadow
                and all(r[k] == d[k] for k in ["prior", "alpha", "init"])
            ]
            key[("shadow" if shadow == "True" else "control") + "_" + tag] = (
                round(np.mean(xs), 3) if d["fixed"] == "False" else ""
            )
    out.append(key)
save("blend_summary", out)
