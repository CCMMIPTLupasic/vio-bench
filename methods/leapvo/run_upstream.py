"""Headless original LEAP-VO; no BA/scatter/selector/precision patches.

Stream the shared M3ED HDF5 or Rosario bag, applying the established stereo
rectification to the left image. Output is raw camera VO in arbitrary units.
Every invocation (including smoke/failure) logs to ClearML from its start.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import types

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = "7667cf31acc62e27e9278940ce093c6fc95b952a"
WEIGHTS = "8bd20f5dde2015748840c509b6dd5b40a78785e06dce5778a35b60749e27c124"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(leap, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(leap), *args])


def verify_upstream(leap):
    if git(leap, "rev-parse", "HEAD").decode().strip() != UPSTREAM:
        raise ValueError("Unexpected upstream revision")
    checks = {}
    for raw in git(leap, "ls-files", "-z", "*.py", "configs/demo.yaml").split(b"\0"):
        if not raw:
            continue
        name = raw.decode()
        actual = (leap / name).read_bytes()
        expected = git(leap, "show", f"{UPSTREAM}:{name}")
        if actual != expected:
            raise ValueError(f"Upstream Python/config modified: {name}")
        checks[name] = hashlib.sha256(actual).hexdigest()
    return checks


def geometry(cal, scale):
    sys.path.insert(0, str(REPO / "tools/m3ed"))
    from stereo_rect import maps, rect_geometry
    import numpy as np
    g = rect_geometry(cal, scale)
    K = np.array([[g['fx'], 0, g['cx']], [0, g['fy'], g['cy']], [0, 0, 1]])
    mp = maps(cal['cam0'], g['R0'], K, (g['width'], g['height']))
    return g, mp


class M3ED:
    def __init__(self, root):
        import h5py
        import numpy as np
        sys.path.insert(0, str(REPO / "tools/m3ed"))
        from m3ed_to_asl import calib
        self.path = root / "m3ed/car_forest_tree_tunnel/car_forest_tree_tunnel_data.h5"
        self.h = h5py.File(self.path, "r")
        o = self.h['ovc']
        left, right = calib(o['left']), calib(o['right'])
        T = np.array(o['imu/calib/T_to_prophesee_left'])
        self.T_P_imu = T
        self.cal = dict(cam0=left, cam1=right,
                        T_imu_cam0=(np.linalg.inv(T) @ left['T_P_cam']).tolist(),
                        T_imu_cam1=(np.linalg.inv(T) @ right['T_P_cam']).tolist())
        self.g, self.mp = geometry(self.cal, 0.5)
        self.ns = np.array(o['ts'], dtype=np.int64) * 1000
        self.indices = np.arange(len(self.ns))
        self.dataset = "m3ed"
        self.sequence = "tree_tunnel"

    def images(self, indices):
        import cv2
        for i in indices:
            raw = self.h['ovc/left/data'][int(i)][..., 0]
            yield cv2.remap(raw, *self.mp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def evaluation_data(self):
        import h5py
        import numpy as np
        path = self.path.with_name('car_forest_tree_tunnel_pose_gt.h5')
        with h5py.File(path,'r') as h:
            poses = np.linalg.inv(np.array(h['Cn_T_C0'])) @ self.T_P_imu
            ts = np.array(h['ts'])*1e-6
        gt = np.column_stack([ts,poses[:,:3,3],np.tile([0.,0.,0.,1.],(len(ts),1))])
        return gt, np.linalg.inv(self.g['T_imu_rect'])[:3,3]


class Rosario:
    def __init__(self, root):
        import numpy as np
        import yaml
        from rosbags.rosbag1 import Reader
        sys.path.insert(0, str(REPO / 'tools'))
        from _common import TYPESTORE
        self.folder = root / 'rosario_v1/sequence_03'
        self.path = self.folder / 'sequence03.bag'
        self.calib_path = self.folder / 'calibration03.yaml'
        self.typestore = TYPESTORE
        k = yaml.safe_load(self.calib_path.read_text())
        self.original_calib = k
        def cam(c):
            return dict(model=c['camera_model'], distortion_model=c['distortion_model'],
                        intrinsics=c['intrinsics'], distortion=c['distortion_coeffs'], resolution=c['resolution'])
        self.cal = dict(cam0=cam(k['cam0']), cam1=cam(k['cam1']),
                        T_imu_cam0=np.linalg.inv(k['cam0']['T_cam_imu']).tolist(),
                        T_imu_cam1=np.linalg.inv(k['cam1']['T_cam_imu']).tolist())
        self.g, self.mp = geometry(self.cal, 1.0)
        left, right, imu = [], [], []
        with Reader(self.path) as r:
            conns = [c for c in r.connections if c.topic in ('/stereo/left/image_raw', '/stereo/right/image_raw', '/imu')]
            for c, _, raw in r.messages(connections=conns):
                m = TYPESTORE.deserialize_ros1(raw, c.msgtype)
                ns = int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec)
                (left if c.topic == '/stereo/left/image_raw' else right if c.topic == '/stereo/right/image_raw' else imu).append(ns)
        rk = np.array(sorted(set(right)), dtype=np.int64)
        pairs, used = [], set()
        for ns in sorted(set(left)):
            j = int(np.searchsorted(rk, ns))
            idx = min((i for i in (j-1, j) if 0 <= i < len(rk)), key=lambda i: abs(int(rk[i])-ns), default=None)
            if idx is not None and abs(int(rk[idx])-ns) < 5_000_000:
                if idx in used:
                    raise ValueError('Repeated right match; input differs from original conversion assumptions')
                used.add(idx)
                if min(imu)+50_000_000 < ns < max(imu)-50_000_000:
                    pairs.append(ns)
        self.ns = np.array(pairs, dtype=np.int64)
        self.indices = np.arange(len(self.ns))
        self.dataset, self.sequence = 'rosario', 'sequence03'

    def images(self, indices):
        import cv2
        from rosbags.rosbag1 import Reader
        from _common import decode_image
        expected = [int(self.ns[i]) for i in indices]
        keep = set(expected)
        n = 0
        with Reader(self.path) as r:
            conns = [c for c in r.connections if c.topic == '/stereo/left/image_raw']
            for c, _, raw in r.messages(connections=conns):
                m = self.typestore.deserialize_ros1(raw, c.msgtype)
                ns = int(m.header.stamp.sec)*10**9 + int(m.header.stamp.nanosec)
                if ns not in keep:
                    continue
                if ns != expected[n]:
                    raise ValueError('Non-monotonic bag image stamps')
                image = decode_image(m, c.msgtype)
                if image.ndim == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                yield cv2.remap(image, *self.mp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                n += 1
                if n == len(expected):
                    return
        raise ValueError(f'Missing selected bag images: {n}/{len(expected)}')

    def evaluation_data(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        k = self.original_calib
        arm_body = Rotation.from_quat(k['imu']['rotation_imu_baselink']).inv().apply(
            np.array(k['gps']['position_gps_baselink'])-np.array(k['imu']['position_imu_baselink']))
        T = np.linalg.inv(self.g['T_imu_rect'])
        return np.loadtxt(self.folder/'sequence03_gt.txt',ndmin=2), T[:3,:3]@arm_body+T[:3,3]


class NoVis:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--leap', required=True, type=Path)
    ap.add_argument('--weights', required=True, type=Path)
    ap.add_argument('--data-root', type=Path, default=Path('/srv/mlteam/workspace'))
    ap.add_argument('--dataset', required=True, choices=['m3ed', 'rosario'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--max-wall-s', type=int, default=7200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from clearml import Task
    started = time.monotonic()
    tag = 'smoke' if a.max_frames else 'full'
    task = Task.init(project_name='vio-bench', task_name=f'leapvo/{a.dataset}/upstream_mono_fp32_s3_seed{a.seed}/{tag}_20261105',
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_streams=True, auto_resource_monitoring=False)
    (a.out/'clearml_task_id.txt').write_text(task.id)
    print('CLEARML_TASK_ID', task.id, flush=True)
    task.add_tags(['ssh-5060ti', 'leapvo-upstream-v1', tag, a.dataset, 'HIG-115'])
    error = None
    try:
        task.connect({k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}, name='run')
        checks = verify_upstream(a.leap)
        if sha(a.weights) != WEIGHTS:
            raise ValueError('Weights digest mismatch')
        (a.out/'upstream_python_sha256.json').write_text(json.dumps(checks, indent=2))
        (a.out/'upstream_build.diff').write_bytes(git(a.leap, 'diff', '--no-ext-diff'))
        import cv2
        import numpy as np
        import torch
        import torch_scatter
        from omegaconf import OmegaConf
        sys.path[:0] = [str(a.leap), str(a.leap/'main')]
        # Only the optional visualizer is replaced. Real torch_scatter and original
        # BA are imported; empty_cache, precision and point selection are untouched.
        vis = types.ModuleType('main.slam_visualizer')
        vis.LEAPVisualizer = NoVis
        sys.modules['main.slam_visualizer'] = vis
        import main.leapvo as LV
        from main.backend.ba import BA
        assert LV.BA is BA
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        src = M3ED(a.data_root) if a.dataset == 'm3ed' else Rosario(a.data_root)
        selected = src.indices[::a.stride]
        total_selected = len(selected)
        if a.max_frames:
            selected = selected[:a.max_frames]
        if len(selected) < 12:
            raise ValueError('At least 12 frames required')
        timestamps = src.ns[selected].astype(float)*1e-9
        if not np.all(np.diff(timestamps) > 0):
            raise ValueError('Non-monotonic input timestamps')
        frame_text = ''.join(f'{int(i)},{int(src.ns[i])}\n' for i in selected)
        (a.out/'frames.csv').write_text(frame_text)
        g = src.g
        intr = {k:g[k].tolist() if hasattr(g[k], 'tolist') else g[k] for k in g}
        provenance = dict(upstream=UPSTREAM, weights_sha256=WEIGHTS,
                          source=dict(path=str(src.path), size=src.path.stat().st_size, mtime_ns=src.path.stat().st_mtime_ns),
                          calibration=src.cal, rectification=intr,
                          frame_manifest_sha256=hashlib.sha256(frame_text.encode()).hexdigest(),
                          raw_frames=len(src.ns), selected_frames=len(selected), full_selected_frames=total_selected,
                          selected_span_s=[float(timestamps[0]),float(timestamps[-1])],
                          torch=torch.__version__, cuda=torch.version.cuda,
                          torch_scatter=torch_scatter.__version__, gpu=torch.cuda.get_device_name(),
                          threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads(),
                          matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                          cudnn_tf32=torch.backends.cudnn.allow_tf32,
                          runner_sha256=sha(__file__), prediction_frame='rectified_left_camera', translation_units='arbitrary')
        (a.out/'provenance.json').write_text(json.dumps(provenance, indent=2))
        task.connect(provenance, name='provenance')
        task.upload_artifact('provenance.json', artifact_object=str(a.out/'provenance.json'))
        cfg = OmegaConf.load(a.leap/'configs/demo.yaml')
        cfg.model.init_dir = str(a.weights)
        cfg.slam.BUFFER_SIZE = 2**int(np.ceil(np.log2(total_selected+64)))
        cfg.data.savedir, cfg.data.name = str(a.out), 'run'
        cfg.save_video = cfg.save_plot = False
        OmegaConf.save(cfg, a.out/'effective_config.yaml')
        images = iter(src.images(selected))
        def tensor(image):
            if image.shape != (g['height'], g['width']):
                raise ValueError(f'Unexpected input image size {image.shape}')
            return torch.from_numpy(np.repeat(image[None], 3, axis=0)).cuda()
        first_pixels = next(images)
        first = tensor(first_pixels)
        intrinsics = torch.tensor([g[k] for k in ('fx','fy','cx','cy')], dtype=torch.float32, device='cuda')
        slam = LV.LEAPVO(cfg, ht=g['height'], wd=g['width'])
        torch.cuda.synchronize()
        setup_s = time.monotonic()-started
        t0 = time.monotonic()
        n = 0
        input_hash = hashlib.sha256()
        for i,t in enumerate(timestamps):
            if time.monotonic()-started > a.max_wall_s:
                raise TimeoutError('Job wall-time ceiling reached')
            # Hash the actual rectified input before it reaches the network.
            pixels = first_pixels if i == 0 else next(images)
            input_hash.update(pixels.tobytes())
            image = first if i == 0 else tensor(pixels)
            slam(float(t), image, intrinsics)
            n += 1
            if n % 100 == 0 or n == len(selected):
                torch.cuda.synchronize()
                elapsed = time.monotonic()-t0
                print(f'frame {n}/{len(selected)} inference {elapsed:.1f}s ({elapsed/n:.3f}s/frame)', flush=True)
                task.get_logger().report_scalar('progress','frames',n,iteration=n)
                (a.out/'progress.json').write_text(json.dumps(dict(processed=n, selected=len(selected), elapsed_s=elapsed)))
        torch.cuda.synchronize()
        inference_s = time.monotonic()-t0
        tf = time.monotonic()
        poses, out_t = slam.terminate()  # upstream returns txyz qwqxqyqz
        torch.cuda.synchronize()
        finalize_s = time.monotonic()-tf
        poses = np.asarray(poses)
        tum = np.column_stack([out_t, poses[:,:3], poses[:,[4,5,6,3]]])
        if len(tum) != len(selected) or not np.isfinite(tum).all():
            raise ValueError('Invalid/incomplete trajectory')
        if not np.allclose(out_t,timestamps,rtol=0,atol=1e-7):
            raise ValueError('Output timestamps do not match input')
        if not np.allclose(np.linalg.norm(tum[:,4:8],axis=1),1,atol=1e-4):
            raise ValueError('Invalid output quaternion')
        np.savetxt(a.out/'traj_camera_tum.txt', tum, fmt='%.9f')
        if not a.max_frames:
            # GT is first read here, after all predictions have been finalized.
            sys.path.insert(0,str(REPO/'eval'))
            from camera_shape_eval import evaluate
            gt, arm = src.evaluation_data()
            max_gap = 2.5*float(np.median(np.diff(timestamps)))
            shape, aligned = evaluate(tum, gt, arm, max_gap)
            np.savetxt(a.out/'gt_tum.txt',gt,fmt='%.9f')
            np.savetxt(a.out/'shape_aligned_and_gt.txt',aligned,fmt='%.9f')
            (a.out/'shape_metrics.json').write_text(json.dumps(shape,indent=2))
            for k,v in shape.items():
                if isinstance(v,(int,float)) and not isinstance(v,bool):
                    task.get_logger().report_single_value(k,v)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            axes = np.argsort(-aligned[:,4:7].std(0))[:2]
            fig,ax = plt.subplots(1,2,figsize=(10,4),layout='constrained')
            ax[0].plot(aligned[:,4+axes[0]],aligned[:,4+axes[1]],c='black',label='GT')
            ax[0].plot(aligned[:,1+axes[0]],aligned[:,1+axes[1]],c='#2563eb',label='Mono, GT-fitted scale')
            ax[0].set_aspect('equal');ax[0].legend();ax[0].set_title('Camera VO shape, metric lever accounted for')
            err = np.linalg.norm(aligned[:,1:4]-aligned[:,4:7],axis=1)
            ax[1].plot(aligned[:,0]-aligned[0,0],err,c='#2563eb')
            ax[1].set_xlabel('Time, s');ax[1].set_ylabel('Position error after fit, m')
            ax[1].set_title('GT scale is evaluation only')
            fig.savefig(a.out/'shape.png',dpi=130);plt.close(fig)
            print('SHAPE_EVALUATION',json.dumps(shape),flush=True)
        stats = dict(raw_frames=len(src.ns), full_selected_frames=total_selected, selected_frames=len(selected),
                     processed_frames=n, output_frames=len(tum), selected_coverage=n/total_selected,
                     setup_s=setup_s, inference_wall_s=inference_s, finalize_s=finalize_s,
                     s_per_processed_frame=inference_s/n, seed=a.seed, stride=a.stride,
                     input_pixels_sha256=input_hash.hexdigest(), precision='fp32', smoke=bool(a.max_frames),
                     total_wall_s=time.monotonic()-started)
        (a.out/'run_stats.json').write_text(json.dumps(stats, indent=2))
        for k,v in stats.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                task.get_logger().report_single_value(k,v)
        print('RESULT',json.dumps(stats),flush=True)
    except BaseException as exc:
        error = exc
        (a.out/'error.txt').write_text(traceback.format_exc())
        task.get_logger().report_single_value('exit_code',1)
        print(traceback.format_exc(),flush=True)
    finally:
        for p in sorted(a.out.glob('*')):
            if p.is_file():
                task.upload_artifact(p.name, artifact_object=str(p))
        task.flush(wait_for_uploads=True)
        fresh = Task.get_task(task_id=task.id)
        required = {'error.txt'} if error else {'traj_camera_tum.txt','run_stats.json','provenance.json','frames.csv','effective_config.yaml'}
        if not error and not a.max_frames:
            required.add('shape_metrics.json')
        if not required.issubset(fresh.artifacts):
            error = RuntimeError('ClearML artifact upload verification failed')
        tid = task.id
        task.close()
        if error:
            Task.get_task(task_id=tid).mark_failed(status_reason=str(error)[:200],force=True)
    if error:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
