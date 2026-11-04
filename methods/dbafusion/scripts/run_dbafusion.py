"""Run DBA-Fusion monocular VIO (no GNSS / odometry) on an ASL-format sequence.

Equivalent to upstream demo_vio_tumvi.py, but: dataset-agnostic via YAML config, ASL
loading/undistortion through asl_to_dbafusion.py, no ground-truth/plot/h5 handling, and
writes a stats JSON (runtime, GPU memory). REQUIRES CUDA + built droid_backends/lietorch
+ the custom gtsam. Must be launched with cwd anywhere; --dbaf_root points at the clone.

Output: --out raw trajectory (`t x y z qx qy qz qw`), convert with to_tum.py.
"""
import argparse
import ast
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbaf_root", required=True, help="DBA-Fusion checkout")
    ap.add_argument("--asl_dir", required=True, help=".../<seq>/asl")
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, help="raw result txt")
    ap.add_argument("--stats", default=None, help="stats json path")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="override config, dotted key, YAML value, e.g. dbaf.max_factors=36")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--start_s", type=float, default=0.0)
    ap.add_argument("--end_s", type=float, default=None)
    ap.add_argument("--depth_npz", default=None,
                    help="metric depth prior on the 1/8 grid (tools/rover/d435_depth_to_t265.py) -> disps_sens")
    ap.add_argument("--depth_until_s", type=float, default=None,
                    help="feed depth only for frames up to this many seconds after the first frame")
    ap.add_argument("--depth_ab", default=None, metavar="SIG_R,SIG_A,SIG_B",
                    help="network depth: prior = a/d + b in inverse depth, (a, b) re-fitted after every frame to the BA "
                         "inverse depths of the keyframes in the buffer, with priors a ~ N(1, SIG_A), b ~ N(0, SIG_B) "
                         "[1/m], residual sigma SIG_R [1/m] on the cell mean; e.g. 0.05,0.1,0.05")
    ap.add_argument("--fix_scale", action="store_true",
                    help="VI init: keep the visual scale (s = 1, upstream disable_scale) instead of the IMU estimate")
    ap.add_argument("--stereo", action="store_true",
                    help="stereo DBA-Fusion (DROID stereo edges i==i): asl_dir must come from undistort_asl.py --stereo "
                         "(cam0+cam1 rectified, intrinsics.yaml with T_imu_rect/baseline_m); the DBA-Fusion checkout must be "
                         "built with patch_build.py --stereo_baseline <baseline_m> (upstream hardcodes 0.1 m)")
    a = ap.parse_args()

    import yaml
    from asl_to_dbafusion import (load_config, read_imu_csv, read_cam_csv, select_frames,
                                  sanity_report, image_stream, T_imu_cam)
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = yaml.safe_load(v)
    cfg = load_config(a.config, overrides)

    # --- import DBA-Fusion modules (they use flat imports from dbaf/) ---
    droot = os.path.abspath(a.dbaf_root)
    sys.path.insert(0, os.path.join(droot, "dbaf"))
    shim = os.path.join(HERE, "shims")
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        sys.path.append(shim)                 # pure-torch fallback
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    assert torch.cuda.is_available(), "CUDA GPU required"
    import gtsam
    import lietorch  # noqa: F401
    import droid_backends  # noqa: F401
    from dbaf import DBAFusion

    mav = os.path.join(a.asl_dir, "mav0")
    imu = read_imu_csv(os.path.join(mav, "imu0", "data.csv"), cfg["imu"]["gyro_unit"])
    cam_t, names = read_cam_csv(os.path.join(mav, "cam0", "data.csv"))
    for m in sanity_report(imu, cam_t, cfg):
        print("[adapter]", m, flush=True)
    idx = select_frames(cam_t, imu[:, 0], cfg["stride"], a.max_frames, a.start_s, a.end_s)
    print(f"[adapter] processing {len(idx)} frames (stride {cfg['stride']})", flush=True)

    d = cfg["dbaf"]
    args = argparse.Namespace(
        weights=a.weights, buffer=d["buffer"], image_size=[240, 320],
        max_factors=d["max_factors"], beta=d["beta"], filter_thresh=d["filter_thresh"],
        warmup=d["warmup"], keyframe_thresh=d["keyframe_thresh"],
        frontend_thresh=d["frontend_thresh"], frontend_window=d["frontend_window"],
        active_window=d["active_window"], inac_range=d["inac_range"],
        frontend_radius=d["frontend_radius"], frontend_nms=d["frontend_nms"],
        backend_thresh=d["backend_thresh"], backend_radius=d["backend_radius"],
        backend_nms=d["backend_nms"], upsample=bool(d["upsample"]),
        visual_only=int(d["visual_only"]), far_threshold=d["far_threshold"],
        translation_threshold=d["translation_threshold"], mask_threshold=d["mask_threshold"],
        skip_edge=list(d["skip_edge"]), save_pkl=False, pklpath="result.pkl",
        show_plot=False, resultpath=a.out, stereo=a.stereo)

    T_imu_cam_used = T_imu_cam(cfg)                            # camera -> IMU/body
    cam1_dir = None
    if a.stereo:
        info = yaml.safe_load(open(os.path.join(a.asl_dir, "intrinsics.yaml")))
        assert "T_imu_rect" in info, "asl_dir is not a stereo rectification (undistort_asl.py --stereo)"
        c = cfg["camera"]
        assert all(abs(float(info[k]) - float(c[k])) < 1e-6 for k in ("fx", "fy", "cx", "cy")), "config K != rectified K"
        T_imu_cam_used = np.array(info["T_imu_rect"], dtype=np.float64)
        b = float(info["baseline_m"])
        po = open(os.path.join(droot, "dbaf", "geom", "projective_ops.py")).read()
        assert f"[-{b:.6f}, 0.0, 0.0" in po, f"DBA-Fusion checkout not patched for baseline {b:.6f} m (patch_build.py --stereo_baseline)"
        cam1_dir = os.path.join(mav, "cam1", "data")
        print(f"[adapter] stereo: baseline {b:.5f} m, T_imu_rect from {a.asl_dir}/intrinsics.yaml", flush=True)

    torch.multiprocessing.set_start_method("spawn", force=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    depth_t = depth_g = None
    if a.depth_npz:
        dz = np.load(a.depth_npz)
        depth_t, depth_g = dz["t"], dz["depth"]
        print(f"[adapter] depth prior {a.depth_npz}: {len(depth_t)} frames, grid {tuple(dz['grid_hw'])}, "
              f"until {a.depth_until_s} s", flush=True)

    ab = None
    if a.depth_ab:
        sr, sa, sb = (float(x) for x in a.depth_ab.split(","))
        ab = {"a": 1.0, "b": 0.0, "sr": sr, "sa": sa, "sb": sb, "raw": {}, "hist": []}

    def refit_ab(video):
        """Alternating step of the joint (pose, depth, a, b) problem: closed-form (a, b) given the current BA inverse
        depths of all buffered keyframes that carry a network prior, then rewrite their disps_sens = a * x + b."""
        n = video.counter.value
        ks, xs = [], []
        for k in range(n):
            x = ab["raw"].get(round(float(video.tstamp[k].item()), 4))
            if x is not None:
                ks.append(k); xs.append(x)
        if len(ks) < 2:
            return
        X = torch.stack(xs); Y = video.disps[ks]
        m = X > 0
        x, y = X[m].double(), Y[m].double()
        N = x.numel()
        Hm = torch.stack([torch.stack([(x * x).sum(), x.sum()]), torch.stack([x.sum(), torch.tensor(float(N), dtype=x.dtype, device=x.device)])])
        g = torch.stack([(x * y).sum(), y.sum()])
        w = 1.0 / (N * ab["sr"] ** 2)                       # data term on the cell mean (cells are correlated)
        H = w * Hm + torch.diag(torch.tensor([1 / ab["sa"] ** 2, 1 / ab["sb"] ** 2], dtype=x.dtype, device=x.device))
        r = w * g + torch.tensor([1 / ab["sa"] ** 2, 0.0], dtype=x.dtype, device=x.device)
        sol = torch.linalg.solve(H, r)
        ab["a"], ab["b"] = float(sol[0]), float(sol[1])
        for k, xk in zip(ks, xs):
            video.disps_sens[k] = torch.where(xk > 0, (ab["a"] * xk + ab["b"]).clamp(min=1e-3), xk)

    def depth_for(t, shape):
        if depth_t is None or (a.depth_until_s is not None and t - cam_t[idx[0]] > a.depth_until_s):
            return None
        k = int(np.argmin(np.abs(depth_t - t)))
        if abs(depth_t[k] - t) > 1e-3 or not depth_g[k].any():
            return None
        g = torch.from_numpy(depth_g[k].astype(np.float32))
        if ab is not None:
            ab["raw"][round(float(t), 4)] = torch.where(g > 0, 1.0 / g.clamp(min=1e-3), g).cuda()
            g = torch.where(g > 0, 1.0 / (ab["a"] / g.clamp(min=1e-3) + ab["b"]).clamp(min=1e-3), g)
        full = g.repeat_interleave(8, 0).repeat_interleave(8, 1)   # DBA samples [3::8, 3::8]
        assert tuple(full.shape) == tuple(shape), (full.shape, shape)
        return full.cuda()

    if a.fix_scale:
        import dbaf_frontend
        cls = next(c for c in vars(dbaf_frontend).values() if isinstance(c, type) and hasattr(c, "VisualIMUAlignment"))
        orig = cls.VisualIMUAlignment
        cls.VisualIMUAlignment = lambda self, t0, t1, ignore_lever, disable_scale=False: \
            orig(self, t0, t1, ignore_lever, disable_scale=True)
        print(f"[adapter] fix_scale: {cls.__name__}.VisualIMUAlignment(disable_scale=True)", flush=True)

    dbaf = None
    n = 0
    n_depth = 0
    cam_dir = os.path.join(mav, "cam0", "data")
    for (t, image, intrinsics) in image_stream(cam_dir, cam_t, names, idx, cfg, cam1_dir):
        if dbaf is None:
            args.image_size = [image.shape[2], image.shape[3]]
            dbaf = DBAFusion(args)
            fe = dbaf.frontend
            fe.all_imu = imu                                   # [t, gyro deg/s, acc]
            fe.all_gnss = []
            fe.all_odo = []
            fe.all_stamp = cam_t[:, None].astype(np.float64)   # all camera stamps (s)
            Tbc = T_imu_cam_used
            dbaf.video.Ti1c = Tbc
            dbaf.video.Tbc = gtsam.Pose3(Tbc)
            dbaf.video.state.set_imu_params([float(x) for x in cfg["imu"]["dbaf_noise"]])
            dbaf.video.init_pose_sigma = np.array(cfg["imu"]["init_pose_sigma"], dtype=np.float64)
            dbaf.video.init_bias_sigma = np.array(cfg["imu"]["init_bias_sigma"], dtype=np.float64)
            fe.translation_threshold = args.translation_threshold
            fe.graph.mask_threshold = args.mask_threshold
        depth = depth_for(t, image.shape[-2:])
        n_depth += depth is not None
        dbaf.track(t, image, depth=depth, intrinsics=intrinsics)
        if ab is not None and depth is not None and dbaf.frontend.is_initialized:   # BA depths exist only after warmup
            refit_ab(dbaf.video)
            ab["hist"].append((float(t), ab["a"], ab["b"]))
        n += 1
        if n % 50 == 0:
            el = time.time() - t_start
            print(f"[run] {n}/{len(idx)} frames, {el:.0f}s, {n/el:.2f} fps, "
                  f"gpu max alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

    dbaf.frontend.result_file.flush()
    dbaf.frontend.result_file.close()
    wall = time.time() - t_start
    if ab is not None and ab["hist"]:
        h = np.array(ab["hist"])
        np.savetxt(os.path.splitext(a.out)[0] + "_ab.txt", h, fmt="%.6f", header="t a b(1/m)")
        print(f"[adapter] depth_ab: final a={ab['a']:.3f} b={ab['b']:.4f}, a range {h[:, 1].min():.3f}..{h[:, 1].max():.3f}", flush=True)
    stats = {"frames_processed": n, "frames_with_depth": n_depth, "depth_ab": a.depth_ab,
             "ab_final": [ab["a"], ab["b"]] if ab else None, "fix_scale": a.fix_scale, "stereo": a.stereo, "wall_time_s": wall, "fps": n / wall if wall > 0 else None,
             "gpu_name": torch.cuda.get_device_name(0),
             "gpu_max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "gpu_max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
             "vi_initialised": bool(dbaf.frontend.video.vi_init_t1 > 0) if hasattr(dbaf.frontend.video, "vi_init_t1") else None,
             "torch": torch.__version__, "cuda": torch.version.cuda}
    print("[stats]", json.dumps(stats), flush=True)
    if a.stats:
        with open(a.stats, "w") as f:
            json.dump(stats, f, indent=2)
    dbaf.terminate()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
