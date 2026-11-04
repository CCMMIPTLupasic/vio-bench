"""E1 (exp/fl-zmap-*): which cells are far static landmarks, by three rules, on a flowcache (E0) npz.

Per causal window of W_s seconds (step step_s), per 5x5 deg cell, with pair baseline K:
  (a) naive    textured and corr(|raw flow|, speed) < RHO_MAX       (raw flow = parallax + gyro rotation)
  (b) window   textured, enough valid frames, LS inverse depth 1/Z + 2 sigma < 1/Z_FAR and residual < tau
  (c) gate     textured and >= GATE_FRAC of the window's moving frames have |1/Z_t| < 1/Z_FAR and |perp| < tau
Other classes: sky (no texture), foe (within 15 deg of the motion direction), nodata, near (b: 1/Z too big),
noisy (b: residual too big).  tau = TAU_PX / fx: the residual threshold is a fixed flow error in pixels (0.6 px, as in
the simulation), converted to radians with the camera's focal length, so a finer camera gets a tighter threshold.

Upgrades (FieldSAFE round, all without stereo, switched by `up`): against grass becoming a "landmark"
  tau_auto  U0: tau = TAU_C x median |perp| of textured cells (the flow noise floor of this run, no GT)
  multik    U1: veto cells that the shortest baseline (K = Ks[0], DIS still tracks) already sees near:
                >= MULTIK_FRAC of the window's valid frames have 1/Z_t > 1/Z_NEAR there
  horizon   U2: veto cells below the ground-at-Z_FAR elevation (gravity 'up' from the accelerometer, camera height
                H_CAM): flat ground there is closer than Z_FAR
  pho       U3: per frame require the flow-free derotated photometric residual pho < PHO_PX (window: median)
"""
import numpy as np

Z_FAR = 40.0
RHO_MAX = 0.3
GATE_FRAC = 0.15
TAU_PX = 0.6
TEX_MIN = 6.0          # mean |Sobel| (gray levels) below this = sky / blank
MIN_D = 0.05           # m, pairs with less GT displacement are ignored (standing still)
TAU_C = 2.0
Z_NEAR, MULTIK_FRAC = 15.0, 0.3
H_CAM, HOR_MARGIN_DEG = 2.0, 1.0
PHO_PX = 1.0
UPGRADES = ("tau_auto", "multik", "horizon", "pho")
CLS = ["nodata", "sky", "foe", "anchor", "near", "noisy"]
C = {c: i for i, c in enumerate(CLS)}


def analyze(z, K=10, W_s=10.0, step_s=1.0, min_valid_px=6, span_deg=None, up=(), pho_px=PHO_PX):
    up = set(up)
    Ks = list(z["Ks"]); kk = Ks.index(K)
    par = z["par"][:, kk].astype(np.float64); perp = z["perp"][:, kk].astype(np.float64)
    cnt = z["cnt"][:, kk]; d = z["d"][:, kk].astype(np.float64)
    tex = z["tex"].astype(np.float64); sin = z["cell_sin"]
    N, nC = par.shape
    dt = float(z["dt_frame"])
    obs = sin > np.sin(np.deg2rad(15))
    valid = (cnt >= min_valid_px) & np.isfinite(par) & (d[:, None] > MIN_D)
    tau = TAU_PX / float(z["K"][0, 0])
    if "tau_auto" in up:
        good = valid & obs[None] & (tex > TEX_MIN)
        tau = TAU_C * float(np.nanmedian(np.where(good, perp, np.nan)))
    if "multik" in up:
        d1 = z["d"][:, 0].astype(np.float64); p1 = z["par"][:, 0].astype(np.float64)
        v1 = (z["cnt"][:, 0] >= min_valid_px) & np.isfinite(p1) & (d1[:, None] > 0.2 * MIN_D)
        near1 = v1 & (p1 / np.maximum(d1[:, None] * sin[None], 1e-9) > 1 / Z_NEAR)
    if "horizon" in up and "up" in z:
        elg = np.degrees(np.arcsin(np.clip(z["up"].astype(np.float64) @ z["cell_ray"].T, -1, 1)))   # (N, nC)
        el_min = -np.degrees(np.arctan(H_CAM / Z_FAR)) - HOR_MARGIN_DEG
    pho = z["pho"][:, kk].astype(np.float64) if ("pho" in up and "pho" in z) else None
    # raw flow magnitude for the naive rule: |R r - r + par e|
    r = z["cell_ray"]; t = z["fwd"]
    e = (r @ t)[:, None] * r - t; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    rot = np.einsum("nij,cj->nci", z["Rrel"][:, kk].astype(np.float64), r) - r[None]
    raw = np.linalg.norm(rot + np.nan_to_num(par)[..., None] * e[None], axis=-1)
    v = d / (K * dt)
    x = d[:, None] * sin[None]                               # par = (1/Z) x
    W = int(round(W_s / dt)); S = int(round(step_s / dt))
    ends = np.arange(W, N + 1, S)
    out = {k: np.zeros((len(ends), nC), np.int8) for k in ("naive", "window", "gate")}
    iz = np.full((len(ends), nC), np.nan, np.float32); res = iz.copy(); frac = iz.copy(); rho = iz.copy()
    vetoes = np.zeros((len(ends), nC), bool)
    for w, b in enumerate(ends):
        a = b - W
        vm = valid[a:b]; P = par[a:b]; X = x[a:b]; Q = perp[a:b]
        n = vm.sum(0)
        Xw = np.where(vm, X, 0); Pw = np.where(vm, P, 0)
        sxx = (Xw ** 2).sum(0); sxy = (Xw * Pw).sum(0)
        izh = np.where(sxx > 0, sxy / np.maximum(sxx, 1e-12), np.nan)
        rr = np.where(vm, P - izh[None] * X, np.nan)
        rms = np.sqrt(np.nanmean(rr ** 2, 0)); pq = np.nanmedian(np.where(vm, Q, np.nan), 0)
        sig = rms / np.sqrt(np.maximum(sxx, 1e-12))
        iz[w], res[w] = izh, np.maximum(rms, pq)
        moving = (d[a:b] > MIN_D).sum()
        izt = np.where(vm, P / np.maximum(X, 1e-9), np.nan)
        hit = vm & (np.abs(izt) < 1 / Z_FAR) & (Q < tau)
        if pho is not None:
            hit &= pho[a:b] < pho_px
        frac[w] = hit.sum(0) / max(moving, 1)
        # naive correlation of raw flow magnitude with speed
        Rw = np.where(vm, raw[a:b], np.nan); V = v[a:b, None] * np.ones((1, nC))
        mr, mv = np.nanmean(Rw, 0), np.nanmean(np.where(vm, V, np.nan), 0)
        cov = np.nanmean((Rw - mr) * (np.where(vm, V, np.nan) - mv), 0)
        sd = np.nanstd(Rw, 0) * np.nanstd(np.where(vm, V, np.nan), 0)
        rho[w] = np.where(sd > 0, cov / np.maximum(sd, 1e-12), np.nan)
        tw = np.nanmean(tex[a:b], 0) > TEX_MIN
        enough = n >= 0.3 * moving
        base = np.where(~tw, C["sky"], np.where(~obs, C["foe"], np.where(~enough, C["nodata"], 0)))
        far = izh + 2 * sig < 1 / Z_FAR
        veto = np.zeros(nC, bool)
        if "multik" in up:
            n1 = v1[a:b].sum(0)
            veto |= (n1 >= 5) & (near1[a:b].sum(0) >= MULTIK_FRAC * np.maximum(n1, 1))
        if "horizon" in up and "up" in z:
            veto |= np.median(elg[a:b], 0) < el_min
        if pho is not None:
            far &= np.nanmedian(np.where(vm, pho[a:b], np.nan), 0) < pho_px
        vetoes[w] = veto
        far &= ~veto; frac[w] = np.where(veto, 0, frac[w])
        out["window"][w] = np.where(base > 0, base, np.where(far & (res[w] < tau), C["anchor"],
                                    np.where(res[w] >= tau, C["noisy"], C["near"])))
        out["gate"][w] = np.where(base > 0, base, np.where(frac[w] >= GATE_FRAC, C["anchor"],
                                  np.where(res[w] >= tau, C["noisy"], C["near"])))
        out["naive"][w] = np.where(base > 0, base, np.where(np.nan_to_num(rho[w], nan=1) < RHO_MAX, C["anchor"], C["near"]))
    t_end = z["t"][ends - 1]
    return dict(ends=ends, t_end=t_end, iz=iz, res=res, frac=frac, rho=rho, tau=float(tau), veto=vetoes, **out)


def metrics(z, A, span_deg=30.0, depth_near=8.0, far_true=30.0, near_true=15.0):
    """label-free metrics per rule (+ depth check when the cache has depth: D435i to ~20 m; FieldSAFE stereo to ~50 m:
    precision = anchors with depth > far_true among anchors with depth either > far_true or < near_true,
    recall = anchors among textured observable cells with depth > far_true)."""
    az = z["cell_az"]; m = {"tau_mrad": A["tau"] * 1e3, "veto_share": float(A["veto"].mean())}
    have_d = "depth_med" in z
    for rule in ("naive", "window", "gate"):
        L = A[rule]
        anc = L == C["anchor"]
        cand = np.isin(L, [C["anchor"], C["near"], C["noisy"]])
        m[f"{rule}/anchor_share"] = float(anc.sum() / max(cand.sum(), 1))
        ok = [(a.sum() >= 3 and np.ptp(az[a]) >= span_deg) for a in anc]
        m[f"{rule}/coverage"] = float(np.mean(ok)) if len(ok) else float("nan")
        runs = []
        for c in range(L.shape[1]):
            x = np.concatenate([[0], anc[:, c].astype(int), [0]]); dx = np.diff(x)
            runs += list(np.nonzero(dx == -1)[0] - np.nonzero(dx == 1)[0])
        m[f"{rule}/lifetime_med_windows"] = float(np.median(runs)) if runs else 0.0
        if have_d:
            ends = A["ends"] - 1
            dm = z["depth_med"][ends]; dv = z["depth_valid"][ends]
            hasd = dv > 0.3
            near = hasd & (dm < depth_near)
            m[f"{rule}/anchor_with_near_depth"] = float((anc & near).sum() / max(anc.sum(), 1))
            m[f"{rule}/textured_with_near_depth"] = float((cand & near).sum() / max(cand.sum(), 1))
            ft = hasd & (dm > far_true); nt = hasd & (dm < near_true)
            if ft.any():
                m[f"{rule}/precision"] = float((anc & ft).sum() / max((anc & (ft | nt)).sum(), 1))
                m[f"{rule}/recall"] = float((anc & ft).sum() / max((cand & ft).sum(), 1))
                m[f"{rule}/n_anchor_with_depth"] = int((anc & (ft | nt)).sum())
    for a, b in (("window", "gate"), ("window", "naive")):
        x, y = A[a] == C["anchor"], A[b] == C["anchor"]
        m[f"jaccard/{a}-{b}"] = float((x & y).sum() / max((x | y).sum(), 1))
    return m


COLORS = {"anchor": (201, 89, 42), "near": (46, 138, 95), "noisy": (18, 138, 201), "sky": (178, 189, 185),
          "foe": (182, 89, 155), "nodata": (90, 90, 90)}   # BGR, page palette


def overlay(cam, z, A, img, w, rules=("naive", "window", "gate")):
    """side-by-side panels: frame with cell classes per rule + 1/Z map (window LS)."""
    import cv2
    az, el = z["cell_az"], z["cell_el"]; h = 2.5
    polys = []
    for a, e in zip(az, el):
        aa = np.radians(np.array([a - h, a + h, a + h, a - h])); ee = np.radians(np.array([e - h, e - h, e + h, e + h]))
        aa = np.concatenate([np.linspace(aa[i], aa[(i + 1) % 4], 5) for i in range(4)])
        ee = np.concatenate([np.linspace(ee[i], ee[(i + 1) % 4], 5) for i in range(4)])
        r = np.stack([np.cos(ee) * np.sin(aa), -np.sin(ee), np.cos(ee) * np.cos(aa)], 1)
        uv = cam.project(r)
        polys.append(None if np.isnan(uv).any() else uv.astype(np.int32))
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    panels = []
    for rule in rules:
        lay = base.copy()
        for c, p in enumerate(polys):
            if p is None:
                continue
            cls = CLS[A[rule][w, c]]
            if cls in ("anchor", "near", "noisy", "foe"):
                cv2.fillPoly(lay, [p], COLORS[cls])
        pan = cv2.addWeighted(lay, 0.45, base, 0.55, 0)
        cv2.putText(pan, rule, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(pan)
    lay = base.copy()
    for c, p in enumerate(polys):
        izv = A["iz"][w, c]
        if p is None or not np.isfinite(izv) or CLS[A["window"][w, c]] in ("sky", "foe", "nodata"):
            continue
        zz = np.clip(np.log10(1 / max(izv, 1e-4)), 0, 3) / 3          # 1 m .. 1000 m
        col = cv2.applyColorMap(np.uint8([[int(255 * zz)]]), cv2.COLORMAP_VIRIDIS)[0, 0].tolist()
        cv2.fillPoly(lay, [p], col)
    pan = cv2.addWeighted(lay, 0.6, base, 0.4, 0)
    cv2.putText(pan, "Z (log 1..1000 m)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    panels.append(pan)
    return np.concatenate([np.concatenate(panels[:2], 1), np.concatenate(panels[2:], 1)], 0)


def overlay_panels(cam, z, panels, img, zrow=None, ztitle="depth (log 1..1000 m)"):
    """2x2 (or 2xN/2) grid: panels = [(title, class row (nC,))] + optional per-cell distance row (m, log color)."""
    import cv2
    az, el = z["cell_az"], z["cell_el"]; h = 2.5
    polys = []
    for a, e in zip(az, el):
        aa = np.radians(np.array([a - h, a + h, a + h, a - h])); ee = np.radians(np.array([e - h, e - h, e + h, e + h]))
        aa = np.concatenate([np.linspace(aa[i], aa[(i + 1) % 4], 5) for i in range(4)])
        ee = np.concatenate([np.linspace(ee[i], ee[(i + 1) % 4], 5) for i in range(4)])
        r = np.stack([np.cos(ee) * np.sin(aa), -np.sin(ee), np.cos(ee) * np.cos(aa)], 1)
        uv = cam.project(r)
        polys.append(None if np.isnan(uv).any() else uv.astype(np.int32))
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out = []
    for title, row in panels:
        lay = base.copy()
        for c, p in enumerate(polys):
            if p is not None and CLS[row[c]] in ("anchor", "near", "noisy", "foe"):
                cv2.fillPoly(lay, [p], COLORS[CLS[row[c]]])
        pan = cv2.addWeighted(lay, 0.45, base, 0.55, 0)
        cv2.putText(pan, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.append(pan)
    if zrow is not None:
        lay = base.copy()
        for c, p in enumerate(polys):
            if p is None or not np.isfinite(zrow[c]) or zrow[c] <= 0:
                continue
            zz = np.clip(np.log10(zrow[c]), 0, 3) / 3
            cv2.fillPoly(lay, [p], cv2.applyColorMap(np.uint8([[int(255 * zz)]]), cv2.COLORMAP_VIRIDIS)[0, 0].tolist())
        pan = cv2.addWeighted(lay, 0.6, base, 0.4, 0)
        cv2.putText(pan, ztitle, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.append(pan)
    if len(out) % 2:
        out.append(np.zeros_like(base))
    half = len(out) // 2
    return np.concatenate([np.concatenate(out[:half], 1), np.concatenate(out[half:], 1)], 0)
