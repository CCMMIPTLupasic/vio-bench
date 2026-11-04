"""Runtime patches for MASt3R-Fusion on ROVER, imported by the generated main_rover.py (see run_m3f.py).

Upstream main.py is used unchanged except for two lines: this module is imported first (it stubs pyrealsense2 and
torchcodec, which dataloader.py imports for live cameras / videos only, when they are not installed), and the OpenGL
viewer (imgui/moderngl/in3d) is replaced by the stubs below, so a headless GPU box needs none of it. Everything else is switched by environment variables:

  M3F_DEPTH_NPZ     D435i depth on the 48x64 grid of T265 cam0 (tools/rover/d435_depth_to_t265.py output). Every
                    pointmap MASt3R predicts for a frame (Frame.update_pointmap: init, tracking, keyframe refresh) is
                    scaled by s = median(d_D435i / z_MASt3R) over the grid cells valid in both, i.e. the pointmaps
                    become metric with the depth sensor's scale; the shape stays MASt3R's.
  M3F_DEPTH_UNTIL_S only frames up to N s after the first image get the depth scale.
  M3F_CAM_CSV       mav0/cam0/data.csv of the input (frame index -> timestamp; MASt3R-Fusion's frame_id = row index).
  M3F_FIX_SCALE=1   VI init keeps the visual scale (VisualIMUAlignment(disable_scale=True)), as DBA-Fusion --fix_scale.
  M3F_DEPTH_LOG     where to write "frame_id s n_cells" per scaled pointmap (at exit).
"""
import atexit
import dataclasses
import importlib
import os
import sys
import types

import numpy as np

GRID_HW, NET_HW = (48, 64), (384, 512)        # 640x480 input -> MASt3R 512x384 -> 8x8 px cells (= the depth npz grid)


def _stub_missing():
    for name, attrs in (("pyrealsense2", {}), ("torchcodec", {}), ("torchcodec.decoders", {"VideoDecoder": None})):
        try:
            importlib.import_module(name)
        except Exception:
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m


_stub_missing()


@dataclasses.dataclass
class WindowMsg:
    is_terminated: bool = False
    is_paused: bool = False
    next: bool = False
    C_conf_threshold: float = 1.5


def run_visualization(*args, **kwargs):
    raise RuntimeError("viewer stubbed out on ROVER runs: pass --no-viz")


class _StateTee:
    """Wraps FactorGraph.fp: for every trajectory row upstream writes, also log the newest keyframe's IMU state
    (t, frame_id, keyframe flag, n_keyframes, velocity xyz, Sim(3) scale, acc bias xyz, gyro bias xyz)."""
    def __init__(self, fp, out, fg):
        self.fp, self.out, self.fg = fp, out, fg
        out.write("# t frame_id is_kf n_kf vx vy vz s ba_x ba_y ba_z bg_x bg_y bg_z  (state of the newest keyframe)\n")

    def writelines(self, lines):
        self.fp.writelines(lines)
        for line in ([lines] if isinstance(lines, str) else lines):
            f = line.split()
            fg = self.fg
            n = len(fg.vs)
            v = np.asarray(fg.vs[-1]).ravel() if n else np.zeros(3)
            s = fg.ss[-1] if len(fg.ss) else 1.0
            b = fg.bs[-1].vector() if len(fg.bs) else np.zeros(6)
            self.out.write(f"{f[0]} {f[15]} {f[16]} {n} {v[0]:.5f} {v[1]:.5f} {v[2]:.5f} {s:.6f} "
                           + " ".join(f"{x:.6f}" for x in b) + "\n")

    def flush(self):
        self.fp.flush()
        self.out.flush()

    def __getattr__(self, name):
        return getattr(self.fp, name)


def _depth_grids(npz, cam_csv, until_s):
    z = np.load(npz)
    t_d, D = z["t"].astype(np.float64), z["depth"].astype(np.float32)
    assert tuple(z["grid_hw"]) == GRID_HW and tuple(z["image_hw"]) == NET_HW, (z["grid_hw"], z["image_hw"])
    rows = np.loadtxt(cam_csv, delimiter=",", dtype=str, comments="#", ndmin=2)
    t_cam = rows[:, 0].astype(np.int64) * 1e-9
    k = np.searchsorted(t_d, t_cam).clip(1, len(t_d) - 1)
    k = np.where(np.abs(t_d[k - 1] - t_cam) < np.abs(t_d[k] - t_cam), k - 1, k)
    ok = np.abs(t_d[k] - t_cam) < 2e-3
    if until_s is not None:
        ok &= t_cam - t_cam[0] <= until_s
    grids = {i: D[k[i]] for i in np.flatnonzero(ok) if (D[k[i]] > 0).sum() >= 20}
    print(f"[rover_patch] depth scale: {len(grids)}/{len(t_cam)} frames have a D435i grid"
          + (f" (until {until_s:g} s)" if until_s is not None else ""), flush=True)
    return grids


def apply():
    import torch
    import mast3r_fusion.frame as fr
    import mast3r_fusion.global_opt as go

    if os.environ.get("M3F_FIX_SCALE") == "1":
        orig_align = go.VisualIMUAlignment

        def align_fixed(*a, **k):
            k["disable_scale"] = True
            return orig_align(*a, **k)
        go.VisualIMUAlignment = align_fixed
        print("[rover_patch] fix_scale: VisualIMUAlignment(disable_scale=True)", flush=True)

    states_path = os.environ.get("M3F_STATES")
    if states_path:
        orig_fg_init = go.FactorGraph.__init__

        def fg_init(self, *a, **k):
            orig_fg_init(self, *a, **k)
            self.fp = _StateTee(self.fp, open(states_path, "w"), self)
        go.FactorGraph.__init__ = fg_init

    npz = os.environ.get("M3F_DEPTH_NPZ")
    if not npz:
        return
    until = os.environ.get("M3F_DEPTH_UNTIL_S")
    grids = _depth_grids(npz, os.environ["M3F_CAM_CSV"], float(until) if until else None)
    cache, log = {}, []
    orig_update = fr.Frame.update_pointmap

    def scale_of(frame_id, X):
        g = grids.get(frame_id)
        if g is None or X.numel() != NET_HW[0] * NET_HW[1] * 3:
            return None
        if frame_id not in cache:
            cache[frame_id] = torch.from_numpy(g).to(X.device)
        gh, gw = GRID_HW
        zc = X.reshape(gh, NET_HW[0] // gh, gw, NET_HW[1] // gw, 3)[..., 2].permute(0, 2, 1, 3).reshape(gh, gw, -1)
        zc = zc.float().median(-1).values
        m = (cache[frame_id] > 0) & (zc > 0.05)
        if int(m.sum()) < 20:
            return None
        s = float(torch.median(cache[frame_id][m] / zc[m]).clamp(0.2, 5.0))
        log.append((frame_id, s, int(m.sum())))
        return s

    def update_pointmap(self, X, C):
        s = scale_of(int(self.frame_id), X)
        return orig_update(self, X * s if s is not None else X, C)
    fr.Frame.update_pointmap = update_pointmap

    def dump():
        p = os.environ.get("M3F_DEPTH_LOG")
        if p and log:
            np.savetxt(p, np.array(log), fmt=["%d", "%.4f", "%d"], header="frame_id s n_cells")
    atexit.register(dump)
