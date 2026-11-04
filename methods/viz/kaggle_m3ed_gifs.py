"""Kaggle CPU kernel: GIFs + frame strips of the M3ED car sequences (tunnel, forest sand road, city) for the stereo report.

Per sequence: the left OVC camera every ~0.8 s; next to it the optical flow magnitude between the two frames DBA-Fusion
actually pairs (3 frames apart = 0.12 s, Farneback at 640x400, i.e. DBA-Fusion's input size before its own resize);
under it the speed over the last 1 s from ground truth and from each method (trajectories from ClearML tasks).
The source frames (~4 GB per sequence) stay on Kaggle; only GIF/PNG/JSON go to ClearML (project vio-bench, viz/m3ed/<seq>).

push:  GPU=0 KN=vio-bench-m3ed-gifs CODE=methods/viz/kaggle_m3ed_gifs.py bash methods/dbafusion/kaggle/push_kaggle.sh
"""
import glob
import json
import os
import shutil
import subprocess
import sys

# v1 (01.11): the three M3ED car sequences (dataset "m3ed", DBA-Fusion pairs frames 3 apart at 25 Hz).
# v2: Rosario sequence03 (ZED 15 Hz, DBA-Fusion takes every 2nd frame -> pairs 2 apart = 0.13 s).
SEQS = {"sequence03": dict(dsid="922bddffbf2b4367931547d7145e1d0f", dataset="rosario", step=2)}
TRAJ = {   # method label -> {seq: (ClearML task id, artifact)}; a sequence missing in a method's dict is skipped
    "DBA 2 cam": {"tree_tunnel": ("1731979982f04945ab9e7e1950b75fa8", "traj_tum.txt"),
                  "car_forest_sand_1": ("19b845ffc14541af81ff05cc2e3dd898", "traj_tum.txt"),
                  "car_urban_day_horse": ("f7d4df08392e487aa52f0036884e0657", "traj_tum.txt"),
                  "sequence03": ("d92f97a9240f4ea39ffd9f32d9c14fa8", "traj_tum.txt")},
    "DBA 1 cam": {"tree_tunnel": ("493007fc003b4c1485211a439b351a22", "traj_tum.txt"),
                  "car_forest_sand_1": ("c77830e3d15a464db6c3863ba6e9d77e", "traj_tum.txt"),
                  "car_urban_day_horse": ("39243bde77d241d6987ec216bae1a3af", "traj_tum.txt"),
                  "sequence03": ("d464b591c3ce47cabd7561db52be37ea", "traj_tum.txt")},
    "ORB 2 cam": {"tree_tunnel": ("6b5988db69c84943bb4d75bdf2c85bde", "traj_tum_run2.txt"),
                  "car_forest_sand_1": ("562d973e8a734d308a09301224d8698b", "traj_tum_run1.txt"),
                  "car_urban_day_horse": ("f942b7c097f74e2a892c8d2f19fa9df1", "traj_tum_run1.txt")},
}
OUT = "/kaggle/working"
N_FRAMES = 110


def creds():
    c = glob.glob("/kaggle/input/**/clearml.conf", recursive=True)
    assert c, "clearml-creds dataset not attached"
    shutil.copy(c[0], os.path.expanduser("~/clearml.conf"))
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "clearml"], check=True)


def speed_at(tr, t, w=1.0):
    if tr is None or t - w < tr[0, 0] or t > tr[-1, 0]:
        return None
    import numpy as np
    p = [np.array([np.interp(x, tr[:, 0], tr[:, i]) for i in (1, 2, 3)]) for x in (t - w, t)]
    return float(np.linalg.norm(p[1] - p[0]) / w)


def main():
    creds()
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from clearml import Dataset, Task
    font = ImageFont.load_default()
    for seq, sc in SEQS.items():
        dsid, step = sc["dsid"], sc["step"]
        src = Dataset.get(dataset_id=dsid).get_local_copy()
        rows = [l.strip().split(",") for l in open(f"{src}/asl/mav0/cam0/data.csv") if l.strip() and not l.startswith("#")]
        gt = np.loadtxt(f"{src}/gt_tum.txt", ndmin=2)
        trs = {}
        for lab, d in TRAJ.items():
            if seq not in d:
                continue
            tid, art = d[seq]
            try:
                trs[lab] = np.loadtxt(Task.get_task(task_id=tid).artifacts[art].get_local_copy(), ndmin=2)
            except Exception as e:
                print(f"!! {seq} {lab}: {e!r}", flush=True)
        idx = np.linspace(0, len(rows) - step - 1, N_FRAMES).astype(int)
        frames, stats = [], []
        for i in idx:
            t = int(rows[i][0]) * 1e-9
            a = cv2.imread(f"{src}/asl/mav0/cam0/data/{rows[i][1]}", 0)
            b = cv2.imread(f"{src}/asl/mav0/cam0/data/{rows[i + step][1]}", 0)
            W, H = 640, int(round(640 * a.shape[0] / a.shape[1]))     # flow at DBA-Fusion's input width
            a, b = cv2.resize(a, (W, H)), cv2.resize(b, (W, H))
            fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
            mag = np.linalg.norm(fl, axis=2)
            stats.append(dict(t=t, flow_med_px=float(np.median(mag)), flow_p95_px=float(np.percentile(mag, 95)),
                              v_gt=speed_at(gt, t), **{f"v_{k}": speed_at(tr, t) for k, tr in trs.items()}))
            col = cv2.applyColorMap(np.clip(mag / 60 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            dh = int(round(400 * H / W))
            left = cv2.cvtColor(cv2.resize(a, (400, dh)), cv2.COLOR_GRAY2RGB)
            right = cv2.cvtColor(cv2.resize(col, (400, dh)), cv2.COLOR_BGR2RGB)
            canvas = Image.new("RGB", (800, 300), (20, 20, 20))
            canvas.paste(Image.fromarray(left), (0, 0))
            canvas.paste(Image.fromarray(right), (400, 0))
            dr = ImageDraw.Draw(canvas)
            s = stats[-1]
            dr.text((6, 4), f"{seq}  t={t - int(rows[0][0]) * 1e-9:5.1f}s", fill=(255, 255, 0), font=font)
            dr.text((406, 4), f"flow {(int(rows[i + step][0]) - int(rows[i][0])) * 1e-9:.2f}s: median {s['flow_med_px']:.0f}px, 95% {s['flow_p95_px']:.0f}px (scale 0-60px)", fill=(255, 255, 0), font=font)
            txt = "speed m/s:  GT " + (f"{s['v_gt']:.1f}" if s["v_gt"] is not None else "-")
            for k in trs:
                v = s.get(f"v_{k}")
                txt += f"   {k} " + ("-" if v is None else f"{v:.1f}" + (f" (x{v / s['v_gt']:.2f})" if s["v_gt"] and s["v_gt"] > 0.5 else ""))
            dr.text((6, 262), txt, fill=(230, 230, 230), font=font)
            frames.append(canvas)
        out = f"{OUT}/{seq}"
        os.makedirs(out, exist_ok=True)
        pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
        pal[0].save(f"{out}/{seq}.gif", save_all=True, append_images=pal[1:], duration=180, loop=0, optimize=True)
        strip = Image.new("RGB", (800, 300 * 4))
        for k, j in enumerate(np.linspace(5, len(frames) - 5, 4).astype(int)):
            strip.paste(frames[j], (0, 300 * k))
        strip.save(f"{out}/{seq}_strip.png", optimize=True)
        json.dump(stats, open(f"{out}/{seq}_stats.json", "w"), indent=1)
        task = Task.init(project_name="vio-bench", task_name=f"viz/{sc['dataset']}/{seq}", reuse_last_task_id=False,
                         auto_connect_frameworks=False, auto_connect_streams=False, auto_resource_monitoring=False)
        task.add_tags(["kaggle", "viz", sc["dataset"], seq])
        for f in sorted(glob.glob(f"{out}/*")):
            task.upload_artifact(os.path.basename(f), artifact_object=f)
        task.flush(wait_for_uploads=True)
        print(f"{seq}: {task.id}, gif {os.path.getsize(f'{out}/{seq}.gif') / 1e6:.1f} MB", flush=True)
        task.close()
        shutil.rmtree(src, ignore_errors=True)


if __name__ == "__main__":
    main()
