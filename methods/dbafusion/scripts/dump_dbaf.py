"""Instrumented run_dbafusion.py: same run, plus a dump of DBA-Fusion internals for figures / init analysis.

usage: python dump_dbaf.py --dump out.npz [--heavy_until 45] [--vi_warmup 12] -- <run_dbafusion.py args>

Recorded (times relative to the first processed frame are NOT applied: raw seconds):
  frames   per processed frame: t, MotionFilter flow magnitude (1 GRU iteration), became-KF flag; for t < heavy_until also
           the 48x64 flow delta and confidence weight of that iteration (float16)
  updates  per frontend update: t1, KF timestamps, KF positions/quats (camera->world), mean disparity per KF,
           edges ii/jj with mean weight, imu_enabled, per-KF velocity/bias (after IMU init); for t < heavy_until also
           the newest KF image (96x128), its disparity map and flow/weight of edge (t1-1 -> t1-2)
  events   KF removals (timestamp, reason), init_VI attempts (window timestamps, var_g, state before/after)
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--heavy_until", type=float, default=45.0, help="seconds after the first frame with grids")
    ap.add_argument("--vi_warmup", type=int, default=None)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    droot = os.path.abspath(rest[rest.index("--dbaf_root") + 1])
    sys.path.insert(0, os.path.join(droot, "dbaf"))
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        sys.path.append(os.path.join(HERE, "shims"))
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import gtsam  # noqa: F401
    import lietorch  # noqa: F401
    import droid_backends  # noqa: F401
    import dbaf as dbaf_mod
    import dbaf_frontend

    F, U, EV = [], [], []
    st = {"t0": None}

    def rel(t):
        return float(t) - st["t0"]

    def heavy(t):
        return rel(t) < a.heavy_until

    def f16(x):
        return x.detach().float().cpu().numpy().astype(np.float16)

    orig_init = dbaf_mod.DBAFusion.__init__

    def init(self, args):
        orig_init(self, args)
        fe, mf, video = self.frontend, self.filterx, self.video
        if a.vi_warmup is not None:
            fe.vi_warmup = a.vi_warmup
        upd = mf.update
        cur = {}

        def mf_update(*x, **k):
            out = upd(*x, **k)
            cur["delta"], cur["weight"] = out[1], out[2]
            return out
        mf.update = mf_update
        mtrack = mf.track

        def mf_track(tstamp, image, depth=None, intrinsics=None):
            if st["t0"] is None:
                st["t0"] = float(tstamp)
            n0 = video.counter.value
            cur.clear()
            mtrack(tstamp, image, depth, intrinsics)
            rec = {"t": float(tstamp), "kf": video.counter.value > n0}
            if "delta" in cur:
                rec["flow"] = float(cur["delta"].norm(dim=-1).mean().item())
                if heavy(tstamp):
                    rec["delta"] = f16(cur["delta"][0, 0]); rec["weight"] = f16(cur["weight"][0, 0])
            if heavy(tstamp):
                rec["img"] = image[0, 0, ::4, ::4].cpu().numpy()
            F.append(rec)
        mf.track = mf_track

        graph = fe.graph
        rmk = graph.rm_keyframe

        def rm_keyframe(ix):
            EV.append({"type": "rm_kf", "t": float(video.tstamp[ix]), "imu": bool(video.imu_enabled), "t1": fe.t1})
            return rmk(ix)
        graph.rm_keyframe = rm_keyframe

        def snap(tag):
            t1 = fe.t1
            if t1 <= 0:
                return None
            P = lietorch.SE3(video.poses[:t1]).inv().data.cpu().numpy()   # camera -> world, [tx ty tz qx qy qz qw]
            r = {"tag": tag, "t1": t1, "tstamp": video.tstamp[:t1].cpu().numpy().copy(), "pose": P,
                 "disp_mean": video.disps[:t1].mean(dim=(1, 2)).cpu().numpy(),
                 "ii": graph.ii.cpu().numpy(), "jj": graph.jj.cpu().numpy(),
                 "w": graph.weight.mean(dim=[0, 2, 3, 4]).cpu().numpy() if graph.ii.numel() else np.zeros(0),
                 "ii_inac": graph.ii_inac.cpu().numpy(), "jj_inac": graph.jj_inac.cpu().numpy(),
                 "imu": bool(video.imu_enabled)}
            try:
                n = min(t1, len(video.state.vs))
                r["vs"] = np.array([np.asarray(v) for v in video.state.vs[:n]])
                r["ba"] = np.array([b.accelerometer() for b in video.state.bs[:n]])
                r["bg"] = np.array([b.gyroscope() for b in video.state.bs[:n]])
                r["wTb"] = np.array([m.matrix()[:3, 3] for m in video.state.wTbs[:n]])
                r["dt_pre"] = np.array([video.state.preintegrations[i].deltaTij() for i in range(max(n - 1, 0))])
            except Exception as e:  # state lists are populated lazily
                r["state_err"] = repr(e)[:100]
            if heavy(video.tstamp[t1 - 1]):
                r["kf_img"] = video.images[t1 - 1, 0, ::4, ::4].cpu().numpy()
                r["kf_disp"] = f16(video.disps[t1 - 1])
                m = (graph.ii == t1 - 1) & (graph.jj == t1 - 2)
                if m.any():
                    k = int(torch.nonzero(m)[0])
                    ht, wd = graph.target.shape[2:4]
                    y, x = torch.meshgrid(torch.arange(ht, device=graph.target.device), torch.arange(wd, device=graph.target.device), indexing="ij")
                    c0 = torch.stack([x, y], -1).float()
                    r["edge_flow"] = f16(graph.target[0, k] - c0); r["edge_w"] = f16(graph.weight[0, k])
            return r

        name = "_DBAFusionFrontend__update"
        fu = getattr(fe, name)

        def fe_update():
            fu()
            s = snap("update")
            if s is not None:
                U.append(s)
        setattr(fe, name, fe_update)

        iv = fe.init_VI

        def init_VI():
            t1 = fe.t1
            win = video.tstamp[t1 - 8:t1].cpu().numpy().copy()
            gs = []
            for i in range(t1 - 8, t1 - 1):
                p = video.state.preintegrations[i]; gs.append(np.asarray(p.deltaVij()) / p.deltaTij())
            gs = np.array(gs); vg = math.sqrt(np.mean(np.sum((gs - gs.mean(0)) ** 2, 1)))
            before = snap("init_before")
            iv()
            EV.append({"type": "init_VI", "t": float(win[-1]), "win": win, "var_g": vg,
                       "dvdt": gs, "accepted": bool(video.imu_enabled), "before": before, "after": snap("init_after")})
        fe.init_VI = init_VI

    dbaf_mod.DBAFusion.__init__ = init

    import run_dbafusion
    sys.argv = [os.path.join(HERE, "run_dbafusion.py")] + rest
    t = time.time()
    try:
        run_dbafusion.main()
    finally:
        import pickle
        with open(a.dump, "wb") as f:
            pickle.dump({"t0": st["t0"], "frames": F, "updates": U, "events": EV, "argv": rest,
                         "vi_warmup": a.vi_warmup}, f, protocol=4)
        print(f"[dump] {len(F)} frames, {len(U)} updates, {len(EV)} events -> {a.dump} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
