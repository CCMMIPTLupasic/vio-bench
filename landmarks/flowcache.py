"""E0 (exp/fl-flowcache): optical flow after gyro derotation, aggregated into 5x5 deg angular cells.

For every frame pair (t, t+K) of a ~10 Hz frame sequence:
  1. rotate frame t+K back into the orientation of frame t with the VN-100 gyro (cv2.remap through unit rays);
  2. DIS flow forward and backward, forward-backward check (< FB_PX px);
  3. per pixel: unit ray r, its displacement dr = ray(p + F) - r, the robot forward axis t (camera frame, from the
     calibration; the rover is non-holonomic), theta = angle(r, t), outward direction e = normalize((t.r) r - t);
     par = dr.e (parallax away from the FOE, rad), perp = dr.(r x e) (rad; should be ~0 for a static point);
  4. per cell: count, median par, median |perp|, MAD of par; per frame: texture; per pair: GT displacement d.
For a static point at depth Z the model is par = (d / Z) sin(theta) (+ noise), so 1/Z = par / (d sin theta).

gyro_check: before the main pass, the rotation implied by raw flow (upper image half, small-angle LS) is compared with
the gyro-predicted one: camera-gyro time lag (grid search) and the rotation between the calibrated and the fitted
gyro->camera axes. The lag is applied in the main pass.
"""
import multiprocessing as mp
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from landmarks.cams import az_el

FB_PX = 0.5
CELL_DEG = 5.0
MIN_SIN = np.sin(np.deg2rad(15))
STRIDE = 2          # pixel subsampling for the per-cell statistics


def dis():
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return d


# ---------------------------------------------------------------- gyro / GT
class Gyro:
    """Integrated VN-100 orientation R_WB(t) (bias = mean of the first `still_s` seconds)."""
    def __init__(self, t, w, still_s=2.0):
        o = np.argsort(t); t, w = t[o], w[o]
        keep = np.concatenate([[True], np.diff(t) > 0]); t, w = t[keep], w[keep]
        self.bias = w[t < t[0] + still_s].mean(0) if still_s > 0 else np.zeros(3)
        dt = np.diff(t, prepend=t[0])
        steps = Rot.from_rotvec((w - self.bias) * dt[:, None])
        q = [Rot.identity()]
        for s in steps[1:]:
            q.append(q[-1] * s)
        self.t = t
        self.slerp = Slerp(t, Rot.concatenate(q))

    def rel(self, ta, tb):
        """R_B(ta)^T R_B(tb) (orientation of body at tb in body at ta), arrays of times."""
        ta = np.clip(ta, self.t[0], self.t[-1]); tb = np.clip(tb, self.t[0], self.t[-1])
        return (self.slerp(ta).inv() * self.slerp(tb)).as_matrix()


def cam_rel(R_cB, R_relB):
    """direction transfer r_{t+K} = R_cB R_relB^T R_cB^T r_t for (..,3,3) R_relB."""
    return R_cB @ np.swapaxes(R_relB, -1, -2) @ R_cB.T


def gt_disp(tg, xyz, ta, tb):
    """|p(tb) - p(ta)| from the prism track (consecutive duplicate samples dropped, linear interpolation)."""
    keep = np.concatenate([[True], np.any(np.diff(xyz, axis=0) != 0, axis=1)])
    tg, xyz = tg[keep], xyz[keep]
    P = lambda t: np.stack([np.interp(t, tg, xyz[:, k]) for k in range(3)], -1)
    return np.linalg.norm(P(tb) - P(ta), axis=-1)


# ---------------------------------------------------------------- gyro check
def flow_rotation(cam, F, mask):
    """small-angle rotation w with ray(p+F) - r ~ w x r, robust LS over mask pixels."""
    v, u = np.nonzero(mask)
    r = cam.rays()[v, u].astype(np.float64)
    r2 = cam.unproject(np.stack([u + F[v, u, 0], v + F[v, u, 1]], 1))
    dr = r2 - r
    # w x r = -[r]x w  ->  A w = dr with A = -[r]x
    A = np.zeros((len(r), 3, 3))
    A[:, 0, 1], A[:, 0, 2] = r[:, 2], -r[:, 1]
    A[:, 1, 0], A[:, 1, 2] = -r[:, 2], r[:, 0]
    A[:, 2, 0], A[:, 2, 1] = r[:, 1], -r[:, 0]
    wts = np.ones(len(r))
    for _ in range(4):
        H = np.einsum("n,nij,nik->jk", wts, A, A); g = np.einsum("n,nij,ni->j", wts, A, dr)
        w = np.linalg.solve(H + 1e-12 * np.eye(3), g)
        res = np.linalg.norm(dr - A @ w, axis=1)
        s = 1.4826 * np.median(res) + 1e-9
        wts = np.minimum(1.0, 2 * s / np.maximum(res, 1e-12))
    return w


def kabsch(A, B):
    """rotation Q minimizing sum |A_i - Q B_i| (rows)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def gyro_check(cam, t_img, imgs, gyro, n_pairs=600, lags=np.arange(-0.15, 0.1501, 0.005)):
    """lag + gyro->camera axes check. cam.R_cB None (unknown extrinsics): R_cB is fitted here (Kabsch of flow rotations
    against body-frame gyro rotations at every lag; best lag wins) and set on cam."""
    rays = cam.rays(); _, el = az_el(rays)
    grid = np.zeros((cam.H, cam.W), bool); grid[::8, ::8] = True
    D = dis(); W = []; T = []
    idx = np.linspace(0, len(imgs) - 2, min(n_pairs, len(imgs) - 1)).astype(int)
    for i in idx:
        F = D.calc(imgs[i], imgs[i + 1], None)
        Fb = D.calc(imgs[i + 1], imgs[i], None)
        fb = fb_err(F, Fb)
        m = grid & (el > -5) & (fb < FB_PX) & in_img(cam, F)
        if m.sum() < 50:
            continue
        W.append(flow_rotation(cam, F, m)); T.append((t_img[i], t_img[i + 1]))
    W = np.array(W); T = np.array(T)
    big = np.linalg.norm(W, axis=1) > np.deg2rad(0.3)        # pairs that actually rotate
    fitted = cam.R_cB is None
    if fitted:
        def body(lag):
            return Rot.from_matrix(np.swapaxes(gyro.rel(T[:, 0] + lag, T[:, 1] + lag), -1, -2)).as_rotvec()
        best = None
        for l in lags:
            G = body(l); Q = kabsch(W[big], G[big])
            c = np.median(np.linalg.norm(W[big] - G[big] @ Q.T, axis=1))
            if best is None or c < best[0]:
                best = (c, Q)
        cam.R_cB = best[1]
    def pred(lag):
        return Rot.from_matrix(cam_rel(cam.R_cB, gyro.rel(T[:, 0] + lag, T[:, 1] + lag))).as_rotvec()
    cost = [np.median(np.linalg.norm(W[big] - pred(l)[big], axis=1)) for l in lags]
    lag = float(lags[int(np.argmin(cost))])
    P = pred(lag)
    # Kabsch: W ~ Q P (Q = correction of the calibrated gyro->camera rotation)
    U, _, Vt = np.linalg.svd(W[big].T @ P[big])
    Q = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    ax = lambda k: float(np.corrcoef(W[big, k], P[big, k])[0, 1]) if big.sum() > 5 else float("nan")
    return dict(lag_s=lag, n_pairs=int(len(W)), n_rotating=int(big.sum()), R_cB_fitted=fitted, R_cB=np.asarray(cam.R_cB).tolist(),
                rot_axes_deg_err=float(np.degrees(np.linalg.norm(Rot.from_matrix(Q).as_rotvec()))),
                resid_deg_median=float(np.degrees(np.median(np.linalg.norm(W[big] - P[big], axis=1)))) if big.any() else None,
                flow_rot_deg_median=float(np.degrees(np.median(np.linalg.norm(W[big], axis=1)))) if big.any() else None,
                corr_xyz=[ax(0), ax(1), ax(2)], cost_curve=[float(np.degrees(c)) for c in cost], lags=lags.tolist(), Q=Q.tolist())


# ---------------------------------------------------------------- helpers
def fb_err(F, Fb):
    H, W = F.shape[:2]
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    bx = cv2.remap(Fb[..., 0], u + F[..., 0], v + F[..., 1], cv2.INTER_LINEAR, borderValue=1e3)
    by = cv2.remap(Fb[..., 1], u + F[..., 0], v + F[..., 1], cv2.INTER_LINEAR, borderValue=1e3)
    return np.hypot(F[..., 0] + bx, F[..., 1] + by)


def in_img(cam, F):
    H, W = F.shape[:2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x, y = u + F[..., 0], v + F[..., 1]
    return (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)


class Cells:
    def __init__(self, cam):
        r = cam.rays()
        az, el = az_el(r)
        self.ia = np.floor(az / CELL_DEG).astype(int); self.ie = np.floor(el / CELL_DEG).astype(int)
        key = (self.ia - self.ia.min()) * 1000 + (self.ie - self.ie.min())
        sub = np.zeros_like(key, bool); sub[::STRIDE, ::STRIDE] = True
        self.keys, lab = np.unique(key[sub], return_inverse=True)
        self.lab = -np.ones(key.shape, int); self.lab[sub] = lab
        self.n = len(self.keys)
        self.az = (self.keys // 1000 + self.ia.min() + 0.5) * CELL_DEG
        self.el = (self.keys % 1000 + self.ie.min() + 0.5) * CELL_DEG
        a, e = np.radians(self.az), np.radians(self.el)
        self.ray = np.stack([np.cos(e) * np.sin(a), -np.sin(e), np.cos(e) * np.cos(a)], 1)
        self.npix = np.bincount(self.lab[sub], minlength=self.n)

    def median(self, x, m):
        """per-cell median of x over pixels where m (and sampled); NaN where empty."""
        lab = self.lab[m]; v = x[m]
        keep = lab >= 0; lab, v = lab[keep], v[keep]
        out = np.full(self.n, np.nan, np.float32); cnt = np.bincount(lab, minlength=self.n)
        if len(v) == 0:
            return out, cnt
        o = np.lexsort((v, lab)); lab, v = lab[o], v[o]
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        nz = cnt > 0
        lo = start[nz] + (cnt[nz] - 1) // 2; hi = start[nz] + cnt[nz] // 2
        out[nz] = 0.5 * (v[lo] + v[hi])
        return out, cnt

    def mean(self, x, m=None):
        lab = self.lab if m is None else np.where(m, self.lab, -1)
        k = lab >= 0
        s = np.bincount(lab[k], weights=x[k], minlength=self.n); c = np.bincount(lab[k], minlength=self.n)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


# ---------------------------------------------------------------- main pass (spawned workers, images via memmap)
_S = {}


def _init(state, img_path):
    """spawn, not fork: a fork after OpenCV's thread pool / ClearML threads ran deadlocks the workers on Linux."""
    cv2.setNumThreads(1)
    _S.update(state)
    _S["imgs"] = np.load(img_path, mmap_mode="r")


def _work(job):
    i, k, R = job
    cam, cells, imgs = _S["cam"], _S["cells"], _S["imgs"]
    D = _S.setdefault("dis", dis())
    a, b = np.ascontiguousarray(imgs[i]), np.ascontiguousarray(imgs[i + k])
    mx, my = cam.derot_maps(R)
    w = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderValue=0)
    wv = cv2.remap(np.ones_like(b), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    F = D.calc(a, w, None); Fb = D.calc(w, a, None)
    H, W = a.shape
    # U3 photometric check, flow-free: after gyro derotation a far static patch matches itself; |a - w| over the local
    # gradient ~ residual image motion in px (grass in the wind / near ground: large; DIS failures do not hide it)
    ab = cv2.GaussianBlur(a, (5, 5), 1.0).astype(np.float32); wb = cv2.GaussianBlur(w, (5, 5), 1.0).astype(np.float32)
    grad = np.hypot(cv2.Sobel(ab, cv2.CV_32F, 1, 0), cv2.Sobel(ab, cv2.CV_32F, 0, 1)) / 8
    pm = wv & _S["fov"] & _S["obs"]
    pdiff, _ = cells.median(np.abs(ab - wb), pm); pgrad, _ = cells.median(grad, pm)
    pho = pdiff / (pgrad + 0.5)
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ok = (fb_err(F, Fb) < FB_PX) & in_img(cam, F) & wv & _S["fov"]
    rays = _S["rays"]
    r2 = cv2.remap(rays, u + F[..., 0], v + F[..., 1], cv2.INTER_LINEAR)
    r2 /= np.maximum(np.linalg.norm(r2, axis=-1, keepdims=True), 1e-9)
    dr = r2 - rays
    par = np.einsum("hwc,hwc->hw", dr, _S["e"]); perp = np.einsum("hwc,hwc->hw", dr, _S["n"])
    ok &= _S["obs"]
    mp_, cnt = cells.median(par, ok)
    mperp, _ = cells.median(np.abs(perp), ok)
    mad, _ = cells.median(np.abs(par - np.nan_to_num(mp_)[np.maximum(cells.lab, 0)]), ok)
    return i, k, mp_, mperp, mad, cnt, float(np.median(np.abs(perp[ok]))) if ok.any() else np.nan, float(ok.mean()), pho


def run(cam, t_img, imgs, gyro_t, gyro_w, gt_t, gt_xyz, Ks=(1, 5, 10, 20), procs=4, depth=None, log=print,
        acc=None, still_s=2.0, lags=np.arange(-0.15, 0.1501, 0.005)):
    """depth: (t, [images]) raw depth registered to the camera (ROVER D435i, mm) or (t, dmed, dval) per-cell stats
    already (FieldSAFE). acc: (t, a) accelerometer in the IMU frame -> per-frame 'up' in camera frame (horizon prior);
    without calibrated forward axis (cam.fwd None) the robot forward = optical axis made horizontal."""
    T0 = time.time()
    gyro = Gyro(gyro_t, gyro_w, still_s=still_s)
    chk = gyro_check(cam, t_img, imgs, gyro, lags=lags)
    log(f"gyro_check: lag {chk['lag_s']*1e3:.0f} ms, axes err {chk['rot_axes_deg_err']:.2f} deg, "
        f"resid {chk['resid_deg_median']} deg of {chk['flow_rot_deg_median']} deg, corr {np.round(chk['corr_xyz'], 3).tolist()}")
    lag = chk["lag_s"]
    cells = Cells(cam)
    rays = cam.rays()
    up = None
    if acc is not None:
        ta, a = acc
        cs = np.cumsum(np.vstack([np.zeros(3), a]), 0)
        lo = np.searchsorted(ta, t_img - 0.5); hi = np.searchsorted(ta, t_img + 0.5)
        uB = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)[:, None]
        up = uB @ np.asarray(cam.R_cB).T
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    if cam.fwd is None:
        u0 = np.median(up, 0); u0 /= np.linalg.norm(u0)
        z = np.array([0, 0, 1.0]); cam.fwd = z - (z @ u0) * u0
    t = cam.fwd / np.linalg.norm(cam.fwd)
    c = rays @ t
    e = c[..., None] * rays - t
    sin = np.linalg.norm(e, axis=-1)
    e = e / np.maximum(sin[..., None], 1e-9)
    fov = _fov_mask(cam, imgs)
    state = dict(cam=cam, cells=cells, rays=rays, e=e.astype(np.float32),
                 n=np.cross(rays, e).astype(np.float32), obs=sin > MIN_SIN, fov=fov)
    N, nK = len(imgs), len(Ks)
    par = np.full((N, nK, cells.n), np.nan, np.float32); perp = par.copy(); mad = par.copy()
    cnt = np.zeros((N, nK, cells.n), np.uint16)
    gperp = np.full((N, nK), np.nan, np.float32); vfrac = gperp.copy(); pho = par.copy()
    d = np.full((N, nK), np.nan, np.float32); Rrel = np.tile(np.eye(3, dtype=np.float32), (N, nK, 1, 1))
    jobs = []
    for kk, k in enumerate(Ks):
        ia = np.arange(N - k)
        if len(ia) == 0:
            continue
        RB = gyro.rel(t_img[ia] + lag, t_img[ia + k] + lag)
        Rc = cam_rel(cam.R_cB, RB)
        Rrel[ia, kk] = Rc
        d[ia, kk] = gt_disp(gt_t, gt_xyz, t_img[ia], t_img[ia + k])
        jobs += [(i, k, Rc[j]) for j, i in enumerate(ia)]
    kidx = {k: j for j, k in enumerate(Ks)}
    tmp = tempfile.mkdtemp(prefix="flowcache_")
    img_path = os.path.join(tmp, "imgs.npy"); np.save(img_path, np.stack(imgs))
    done, T1 = 0, time.time()
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(state, img_path)) as pool:
        for i, k, a, b, m, n, gp, vf, ph in pool.imap_unordered(_work, jobs, chunksize=8):
            kk = kidx[k]
            pho[i, kk] = ph
            par[i, kk], perp[i, kk], mad[i, kk], cnt[i, kk] = a, b, m, n
            gperp[i, kk], vfrac[i, kk] = gp, vf
            done += 1
            if done % 200 == 0:
                log(f"  pairs {done}/{len(jobs)}  {done / (time.time() - T1):.1f}/s")
    shutil.rmtree(tmp, ignore_errors=True)
    gx = cv2.Sobel  # texture: mean gradient magnitude per cell
    tex = np.stack([cells.mean(np.hypot(gx(im, cv2.CV_32F, 1, 0), gx(im, cv2.CV_32F, 0, 1)), fov) for im in imgs]).astype(np.float32)
    out = dict(t=t_img, Ks=np.array(Ks), dt_frame=float(np.median(np.diff(t_img))),
               cell_az=cells.az, cell_el=cells.el, cell_ray=cells.ray, cell_npix=cells.npix,
               cell_sin=np.linalg.norm(np.cross(cells.ray, t), axis=1),
               par=par, perp=perp, mad=mad, cnt=cnt, tex=tex, pho=pho,
               d=d, Rrel=Rrel, gperp=gperp, vfrac=vfrac, fwd=t, lag=lag, R_cB=cam.R_cB, K=cam.K,
               gyro_bias=gyro.bias)
    if up is not None:
        out["up"] = up.astype(np.float32)
    if depth is not None and len(depth) == 3:   # per-cell stats already
        td, dm, dv = depth
        j = np.clip(np.searchsorted(td, t_img), 0, len(td) - 1)
        out.update(depth_med=dm[j], depth_valid=dv[j], depth_dt=np.abs(td[j] - t_img))
    elif depth is not None:   # (t_depth, [uint16 mm images registered to this camera])
        td, dims = depth
        j = np.clip(np.searchsorted(td, t_img), 0, len(td) - 1)
        dmed = np.full((N, cells.n), np.nan, np.float32); dval = dmed.copy()
        for i in range(N):
            z = dims[j[i]].astype(np.float32) * 1e-3
            if z.shape != (cam.H, cam.W):
                z = cv2.resize(z, (cam.W, cam.H), interpolation=cv2.INTER_NEAREST)
            m = (z > 0.1) & (z < 20)
            dmed[i], _ = cells.median(z, m)
            dval[i] = cells.mean(m.astype(np.float32))
        out.update(depth_med=dmed, depth_valid=dval, depth_dt=np.abs(td[j] - t_img))
    out["wall_s"] = time.time() - T0
    return out, chk


def _fov_mask(cam, imgs):
    """pixels that are ever non-black (fisheye image circle, vignetting)."""
    m = np.max(np.stack(imgs[:: max(1, len(imgs) // 50)]), axis=0) > 8
    return cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
