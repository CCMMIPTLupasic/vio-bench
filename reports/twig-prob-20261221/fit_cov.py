"""Estimate additive error of the *applied* disparity, in pixels.

The six nuisance parameters are relative translation scaled by fB, plus
a residual gyro rotation measured in pixels at the focal length. All slide
together with the added disparity. Input is already calibrated.
"""

import numpy as np


def fit(A, B, d, K, R, *, parallax=0.0, rot_sd=1.0, sd=0.3, flow=0.6, niter=6, odr=False, relative=0., mode="base", excess=None):
    if len(A) < 20 or R is None:
        return
    f = np.diag(K)[:2]
    x = np.einsum('ij,kj->ik',(A-K[:2,2])/f,R[:,:2]) + R[:, 2]
    y = (B - K[:2, 2]) / f
    z = f * (x[:, :2] - x[:, 2:] * y)
    good = (np.sum(z * z, axis=1) > parallax**2) & (d > 0) & np.isfinite(d)
    if good.sum() < 20:
        return
    if relative:flow=np.hypot(flow,relative*np.linalg.norm(A[good]-B[good],axis=1))
    if excess is not None: excess=excess[good]
    x = x[good]
    y = y[good]
    z = z[good]
    d = np.asarray(d[good], float)
    M = np.zeros((len(d), 2, 3))
    M[:, 0, 0] = f[0]
    M[:, 1, 1] = f[1]
    M[:, :, 2] = -y * f
    W = np.zeros((len(d), 3, 3))
    W[:, 0, 1] = x[:, 2]
    W[:, 0, 2] = -x[:, 1]
    W[:, 1, 2] = x[:, 0]
    W -= W.transpose(0, 2, 1).copy()
    L = (M @ W) / f.mean()
    w0 = 1.0 / (4.0 + d * d)
    p = np.zeros(7)
    D = M * d[:, None, None]
    H = np.einsum("ijk,ijl,i->kl", D, D, w0)
    try:
        p[:3] = np.linalg.solve(H, -np.einsum("ijk,ij,i->k", D, z, w0))
    except np.linalg.LinAlgError:
        return
    prior = np.diag([0.0, 0.0, 0.0, rot_sd**-2, rot_sd**-2, rot_sd**-2, 0.0])
    J = np.empty((len(x), 2, 7))
    J[:, :, 3:6] = L
    for j in range(niter):
        u = M @ p[:3]
        J[:, :, :3] = M * (d + p[6])[:, None, None]
        J[:, :, 6] = u
        err = z + u * (d + p[6])[:, None] + L @ p[3:6]
        uu = sd**2 / (flow**2 + sd**2 * (u * u).sum(1))
        if mode not in ('base','softpoint'):
            norm2=np.sum(u*u,axis=1)
            if mode=='self':
                ext=(np.sum(err*u,axis=1)**2)/np.maximum(norm2,1.e-12)
            else:
                ext=excess
            if mode in ('isotropic','normalized'):
                flow=np.sqrt(.6**2+ext)
                uu=sd**2/(flow**2+sd**2*norm2)
            else:
                extra=ext/np.maximum(norm2,1.e-12)
                uu=(sd**2+extra)/(flow**2+(sd**2+extra)*norm2)
        # For a fixed pose, the optimal latent disparity correction is
        # minus Cov(disparity, residual) times the inverse residual covariance.
        if odr:
            dd=-uu*(u*err).sum(1)
            J[:,:,:3]=M*(d+p[6]+dd)[:,None,None]
        wr = (err - u * (uu * (u * err).sum(1))[:, None]) / np.square(flow).reshape(-1,1)
        wJ = (J - np.einsum("ij,ik,i->ijk", u, np.einsum("ij,ijk->ik", u, J), uu)) / np.square(flow).reshape(-1,1,1)
        dist = (err * wr).sum(1)
        w = 1 / (1 + dist / (16 if j < 2 else 4))
        if mode=='normalized':
            prior[3:6,3:6]=np.eye(3)*np.mean(.6**2/flow**2)/rot_sd**2
        if mode=='softpoint':
            w=w*.6**2/(.6**2+excess)
        H = np.einsum("ijk,ijl,i->kl", J, wJ, w) + prior
        g = -np.einsum("ijk,ij,i->k", J, wr, w) - prior @ p
        try:
            v = np.linalg.solve(H[:-1, :-1], H[:-1, -1])
            info = H[-1, -1] - v @ H[:-1, -1]
            if info < 0.1:
                return
            step = np.linalg.solve(H[:-1, :-1], g[:-1])
        except np.linalg.LinAlgError:
            return
        db = np.clip((g[-1] - v @ g[:-1]) / info, -1.5, 1.5)
        p[:-1] += step - v * db
        p[-1] += db
        if abs(p[-1]) > 6:
            return
    if not np.isfinite(p).all() or info < 1 or (dist < 9).sum() < 20:
        return
    # t(b=0) ~= t_hat + v_t * b_hat. The first-order conversion
    # from offset to metric scale depends on the distribution of depths.
    return p[3:6] / f.mean(), np.linalg.inv(H)[3:6,3:6]/f.mean()**2, np.median(dist), len(d)
