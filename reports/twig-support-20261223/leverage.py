from winter import *


def both(pkt):
    a = np.load(f"inputs/winter{pkt}.npz")
    ct, lk = a["ct"], a["klt"]
    K, R, L = a["K"], a["R"], a["lever"]
    k = fit(lk, K, R)
    ans = []
    for name, o in [("ct", ct), ("klt", lk)]:
        near = np.load(f"{name}{pkt}.npz")["margin"] >= -12
        shift = project(o, K, R, k) - project(o, K, R, k * 0)
        s = norm(shift) ** 2
        residual = o[:, 2:4] - project(o, K, R, k * 0)

        def loss(t):
            vec = rays(o, K, R) + t * o[:, 4, None]
            r = (o[:, 2:4] - K[:2, 2]) * vec[:, 2:] - vec[:, :2] * np.diag(K)[:2]
            return np.log1p((norm(r) / 1.5) ** 2)

        def step(t):
            return norm(R @ L + t - L)

        for tag, t0 in [("zero", k * 0), ("moving", k)]:
            t = fit(o, K, R, t0)
            r = dict(
                pkt=pkt,
                name=name,
                seed=tag,
                step=step(t),
                cost=loss(t).sum(),
                cost_in=loss(t)[near].sum(),
                cost_out=loss(t)[~near].sum(),
                share_points=near.mean(),
                share_sensitivity=s[near].sum() / s.sum(),
                d_in=np.median(1 / o[near, 4]),
                d_out=np.median(1 / o[~near, 4]),
            )
            ans.append(r)
            print(pkt, name, tag, *[round(float(x), 3) for x in list(r.values())[3:]])
    return ans


if __name__ == "__main__":
    save("leverage", both(769) + both(805))
