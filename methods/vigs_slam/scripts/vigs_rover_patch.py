"""Runtime patches for VIGS-SLAM on ROVER, imported first by the generated demo_rover.py (see run_vigs.py).

Always: stub the packages the run never calls but imports at module level when they are not installed —
glfw (viewer), torch_scatter (replaced by the equivalent torch index_add_/scatter_reduce ops it is used for in geom/ba.py and
droid_net.py) and open3d (Gaussian-map GUI and RGB-D point-cloud helpers; tracking and the online map do not use it).

VIGS_DEPTH_NPZ (D435i variant, mirrors DBA-Fusion depth_fix): the per-keyframe depth prior comes from the D435i depth
projected onto T265 cam0 (tools/rover/d435_depth_to_t265.py grid, 48x64 cells of 10x10 px at 640x480) instead of the
Omnidata network, and it is used as METRIC depth:
  * MotionFilter.prior_extractor returns the D435i grid resized (nearest) to the network image, 0 = no prior
    (VIGS masks those pixels out: disps_prior > 0); normals = 0 (only the Gaussian map uses them).
  * the per-keyframe 2x2 prior scales (dscales, JDSA) stay at 1: JDSA's Schur solve is replaced by the per-pixel
    update with dso = 0 (upstream's solve is singular when prior cells are empty),
  * DepthVideo.normalize (mean depth -> 1 m gauge at init) is a no-op: the map stays in metres,
  * IMU init keeps the visual scale (TrackFrontend.imu_init_fix_scale = True, upstream option).
VIGS_CAM_CSV: mav0/cam0/data.csv (timestamps of the input frames).
"""
import importlib
import os
import sys
import types

import numpy as np


class _AnyMeta(type):
    def __getattr__(cls, name):                             # class-level attributes too (VerbosityLevel.Error, ...)
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any


class _Any(metaclass=_AnyMeta):
    """Stand-in object/class for stubbed modules: any attribute, call or subclassing works."""
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Any()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any


def _missing(name):
    try:
        importlib.import_module(name)
        return False
    except Exception:
        return True


def _stub_gui():
    for name in ("glfw",):                                  # slam_gui.py, imported by gs_backend even without --gsvis
        if _missing(name):
            sys.modules[name] = _StubModule(name)
            print(f"[vigs_rover_patch] {name} stubbed", flush=True)


def _stub_open3d():
    if not _missing("open3d"):
        return
    for name in ("open3d", "open3d.visualization", "open3d.visualization.gui", "open3d.visualization.rendering",
                 "open3d.geometry", "open3d.camera", "open3d.utility"):
        sys.modules[name] = _StubModule(name)
        if "." in name:                                     # `import open3d.visualization.gui as gui` walks attributes
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[name])
    print("[vigs_rover_patch] open3d stubbed", flush=True)


def _stub_torch_scatter():
    if not _missing("torch_scatter"):
        return
    import torch

    def _expand(index, src, dim):
        dim = dim % src.dim()
        shape = [1] * src.dim()
        shape[dim] = -1
        return index.view(shape).expand_as(src), dim

    def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
        dim = dim % src.dim()
        if index.dim() == 1:
            n = int(index.max()) + 1 if dim_size is None else dim_size
            shape = list(src.shape)
            shape[dim] = n
            return torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(dim, index, src)
        n = int(index.max()) + 1 if dim_size is None else dim_size
        shape = list(src.shape)
        shape[dim] = n
        return torch.zeros(shape, dtype=src.dtype, device=src.device).scatter_add_(dim, index, src)

    def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
        dim = dim % src.dim()
        s = scatter_sum(src, index, dim, dim_size=dim_size)
        ones = torch.ones(src.shape[dim], dtype=src.dtype, device=src.device)
        cnt = torch.zeros(s.shape[dim], dtype=src.dtype, device=src.device).index_add_(0, index if index.dim() == 1 else index.flatten(), ones)
        shape = [1] * s.dim()
        shape[dim] = -1
        return s / cnt.clamp(min=1).view(shape)

    m = types.ModuleType("torch_scatter")
    m.scatter_sum, m.scatter_add, m.scatter_mean = scatter_sum, scatter_sum, scatter_mean
    sys.modules["torch_scatter"] = m
    print("[vigs_rover_patch] torch_scatter replaced by torch ops", flush=True)


_stub_open3d()
_stub_gui()
_stub_torch_scatter()


def _depth_lookup(npz, cam_csv):
    z = np.load(npz)
    t_d, D = z["t"].astype(np.float64), z["depth"].astype(np.float32)
    t_cam = np.loadtxt(cam_csv, delimiter=",", dtype=str, comments="#", ndmin=2)[:, 0].astype(np.int64) * 1e-9

    def get(t):
        k = int(np.clip(np.searchsorted(t_d, t), 1, len(t_d) - 1))
        k = k - 1 if abs(t_d[k - 1] - t) < abs(t_d[k] - t) else k
        return D[k] if abs(t_d[k] - t) < 2e-3 else None
    n = sum(get(t) is not None for t in t_cam)
    print(f"[vigs_rover_patch] D435i prior: {n}/{len(t_cam)} frames have a grid", flush=True)
    return get


def apply():
    """Called from demo_rover.py after the vigs/ directory is on sys.path."""
    npz = os.environ.get("VIGS_DEPTH_NPZ")
    if not npz:
        return
    import cv2
    import torch
    import depth_video
    import motion_filter
    import track_frontend

    get = _depth_lookup(npz, os.environ["VIGS_CAM_CSV"])
    stats = {"frames": 0, "with_depth": 0}

    orig_track = motion_filter.MotionFilter.track

    def track(self, t, tstamp, *a, **k):
        self._rover_tstamp = float(tstamp)
        return orig_track(self, t, tstamp, *a, **k)
    motion_filter.MotionFilter.track = track

    def prior_extractor(self, im_tensor):
        h, w = im_tensor.shape[-2:]
        g = get(getattr(self, "_rover_tstamp", -1.0))
        stats["frames"] += 1
        if g is None:
            depth = np.zeros((h, w), np.float32)
        else:
            stats["with_depth"] += 1
            depth = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(depth).cuda(), torch.zeros(3, h, w, device="cuda")
    motion_filter.MotionFilter.prior_extractor = prior_extractor

    import geom.ba as ba

    def schur_fixed_scales(C, w, Hs, Es, vs, ep=0.1, lm=0.0001, dzcov=False):
        """JDSA's solve with the 2x2 prior scales held at their value (dso = 0): the depth update is the plain
        per-pixel one, dz = w / C, cov = 1 / C. Upstream solves for dso through a Schur complement that becomes
        singular when whole prior cells are empty (D435i has no return on sky / far grass): linalg.inv(L) crashed."""
        B, M, HW = C.shape
        Q = 1.0 / C
        dso = torch.zeros(B, M, Hs.shape[-1], device=C.device, dtype=C.dtype)
        return dso, Q * w.reshape(B, M, HW), Q.reshape(M, HW)
    ba.schur_solve_mono_prior = schur_fixed_scales

    orig_norm = depth_video.DepthVideo.normalize
    depth_video.DepthVideo.normalize = lambda self, enforce_scale=None: orig_norm(self, enforce_scale=1.0)

    orig_init = track_frontend.TrackFrontend.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.imu_init_fix_scale = True
    track_frontend.TrackFrontend.__init__ = init
    print("[vigs_rover_patch] D435i metric prior: prior_extractor, dscales fixed, normalize off, imu_init_fix_scale", flush=True)


def dump_states(vigs, tstamps_full, out):
    """Keyframe states at the end of the run: t, T_WC (tx ty tz qx qy qz qw), world velocity, gyro + acc bias."""
    import lietorch
    v = vigs.video
    n = v.counter.value
    idx = v.tstamp[:n].cpu().numpy().astype(int)
    np.savez(os.path.join(out, "kf_states.npz"), t=np.asarray(tstamps_full).ravel()[idx],
             T_wc=lietorch.SE3(v.poses[:n]).inv().data.cpu().numpy(), vel_w=v.velos_w[:n].cpu().numpy(),
             bias_g_a=v.biass_w[:n].cpu().numpy(), imu_initialized=bool(getattr(v, "IMU_initialized", False)))
