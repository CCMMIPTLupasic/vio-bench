from winter import norm, save
from tree import camera
from motion_bias import Rotation
import numpy as np

rows = []
for n in ("straight", "bend"):
    a = np.load("inputs/" + n + ".npz")
    b = np.load("inputs/" + n + "_poses.npz")
    R, p = camera(a)
    l = b["live"]
    body = Rotation.from_quat(l[:, 4:])
    for name, r, u in [
        ("klt", Rotation.from_quat(b["rot"]), b["klt"]),
        (
            "live",
            body * Rotation.from_matrix(a["T"][:3, :3]),
            l[:, 1:4] + body.apply(a["T"][:3, 3]),
        ),
    ]:
        for k in (1, 3):
            a0 = R[:-k].inv().apply(p[k:] - p[:-k])
            a1 = r[:-k].inv().apply(u[k:] - u[:-k])
            d = norm(a0 - a1)
            angle = ((r[:-k].inv() * r[k:]).inv() * (R[:-k].inv() * R[k:])).magnitude()
            rows.append(
                dict(
                    clip=n,
                    model=name,
                    k=k,
                    translation_m=np.median(d),
                    translation_p90=np.percentile(d, 90),
                    angle_deg=np.median(np.degrees(angle)),
                )
            )
save("motion", rows)
stats = []
for gap in (0.5, 1.0, 2.0):
    for zone in ("inside", "edge", "outside"):
        good = []
        for pkt in [769, 805]:
            z = np.load(f"ct{pkt}.npz")
            mask = {
                "inside": z["margin"] > 12,
                "edge": abs(z["margin"]) <= 12,
                "outside": z["margin"] < -12,
            }[zone]
            good.extend(z["residual"][mask & z["close"] & (z["local_gap"] <= gap)])
        stats.append(
            dict(
                gap=gap,
                zone=zone,
                n=len(good),
                over3=sum(np.array(good) > 3),
                median=np.median(good),
            )
        )
save("consensus", stats)
