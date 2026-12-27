"""Navigation streams for the held-out Rosario v2 check."""

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.night.row_prior import reference
from tools.route_map.night.v2reader import P, Reader, directory, typestore


def decode(P=P):
    data = {}
    with Reader(P / "ros_odom_fix.bag") as r:
        odom = []
        for c, t, a in r.messages():
            m = typestore.deserialize_ros1(a, c.msgtype)
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            odom.append([t * 1.0e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        data["wheel"] = np.asarray(odom)
    with Reader(P / "ros_ppk_gnss.bag") as r:
        for c in r.connections:
            if not c.topic.endswith("/fix"):
                continue
            k = c.topic[1:8]
            points = []
            for _, t, a in r.messages(connections=[c]):
                m = typestore.deserialize_ros1(a, c.msgtype)
                points.append(
                    [
                        t,
                        m.latitude,
                        m.longitude,
                        m.altitude,
                        m.status.status,
                        *np.diag(m.position_covariance.reshape(3, 3)),
                    ]
                )
            data[k] = np.asarray(points)
    np.savez(P / "v2nav.npz", **data)
    return data


if __name__ == "__main__":
    data = decode()
    cons, ch = directory()
    t0 = ch[0].start_time * 1.0e-9
    for i in [31, 34, 35, 36, 24]:
        count = [j for j, x in enumerate(ch) if i in x.connection_counts]
        print(
            i,
            cons[i].msgtype,
            len(count),
            np.median([ch[j + 1].pos - ch[j].pos for j in count]),
            count[:6],
        )
    ref = reference(data["reach_1"])
    tr = data["wheel"]
    print(
        "quality",
        np.unique(data["reach_1"][:, 4], return_counts=True),
        np.ptp(ref[:, 1:3], 0),
        np.ptp(tr[:, 1:3], 0),
    )
    y = np.stack([np.interp(tr[:, 0], ref[:, 0], v) for v in ref[:, 1:3].T], axis=1)
    print(
        np.c_[
            (tr[:, 0] - t0),
            tr[:, 1:3],
            Rotation.from_quat(tr[:, 4:8]).as_euler("ZYX", degrees=True)[:, 0],
            y,
        ][::500].round(1)
    )
