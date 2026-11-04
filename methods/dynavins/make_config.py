"""VINS-Fusion / DynaVINS stereo-inertial config (+ camodocal camera yamls) for ROVER T265 or an M3ED sequence, raw images.

ROVER: T265 fisheye pair, equidistant -> camodocal KANNALA_BRANDT, 848x800 30 Hz, BMI055 noise from the Kalibr calib.
M3ED:  OVC pair from <seq>/calib.yaml (pinhole radtan -> PINHOLE, equidistant -> KANNALA_BRANDT), VN-100T noise.
IMU noise (--noise): kalibr = Kalibr densities x 2 (as the ORB-SLAM3 / DBA-Fusion configs of vio-bench); d455 = the
DynaVINS RealSense D455 config (BMI055, the T265 IMU chip); viode = the DynaVINS VIODE default. DynaVINS diverges on
ROVER with kalibr: an IMU this confident makes every visual residual look like an outlier and the weights collapse
(garden 60 s check, 01.11), so the runs use d455 on ROVER and viode on M3ED. Everything else as the VIODE stereo config
of DynaVINS, except multiple_thread 0 (offline runner) and no loop closure.

    python methods/dynavins/make_config.py rover <calib_t265.yaml> <out dir>
    python methods/dynavins/make_config.py m3ed <seq dir with calib.yaml> <out dir>
"""
import argparse
import os

import numpy as np
import yaml

NOISE_X = 2.0
NOISE = {"d455": dict(acc_n=0.278568031016, gyr_n=0.024937606912, acc_w=0.000827382177682, gyr_w=1.71512255197e-05),
         "viode": dict(acc_n=0.2, gyr_n=0.05, acc_w=0.02, gyr_w=4.0e-5)}


def cam_yaml(path, c, name):
    w, h = c["resolution"]
    fx, fy, cx, cy = c["intrinsics"]
    d = [float(x) for x in c["distortion"]]
    fish = c.get("model", c.get("distortion_model")) in ("equidistant", "fisheye", "kb4")
    L = ["%YAML:1.0", "---", f"model_type: {'KANNALA_BRANDT' if fish else 'PINHOLE'}", f"camera_name: {name}",
         f"image_width: {w}", f"image_height: {h}"]
    if fish:
        L += ["projection_parameters:", f"   k2: {d[0]}", f"   k3: {d[1]}", f"   k4: {d[2]}", f"   k5: {d[3]}",
              f"   mu: {fx}", f"   mv: {fy}", f"   u0: {cx}", f"   v0: {cy}"]
    else:
        L += ["distortion_parameters:", f"   k1: {d[0]}", f"   k2: {d[1]}", f"   p1: {d[2]}", f"   p2: {d[3]}",
              "projection_parameters:", f"   fx: {fx}", f"   fy: {fy}", f"   cx: {cx}", f"   cy: {cy}"]
    open(path, "w").write("\n".join(L) + "\n")
    return w, h


def mat(name, T):
    return [f"{name}: !!opencv-matrix", "   rows: 4", "   cols: 4", "   dt: d",
            "   data: [" + ", ".join(f"{x:.12f}" for x in np.asarray(T, float).ravel()) + "]"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rig", choices=("rover", "m3ed"))
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--result-dir", default=None, help="output_path in the config (default: out)")
    ap.add_argument("--noise", choices=("kalibr", "d455", "viode"), default="kalibr")
    ap.add_argument("--rect", default=None, help="intrinsics.yaml of a stereo-rectified pair (tools/rover/undistort_asl.py "
                    "--stereo, tools/m3ed/stereo_rect.py): pinhole without distortion, T_imu_rect, right camera at +baseline_m x")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.rig == "rover":
        c = yaml.safe_load(open(a.src))
        cams = [c["cam0"], c["cam1"]]
        T = [c["cam0"]["T_imu_cam"], c["cam1"]["T_imu_cam"]]
        q = c["imu"]
        n = dict(acc_n=q["accelerometer_noise_density"], gyr_n=q["gyroscope_noise_density"],
                 acc_w=q["accelerometer_random_walk"], gyr_w=q["gyroscope_random_walk"])
        max_depth, min_dist = 10.0, 30
    else:
        c = yaml.safe_load(open(f"{a.src}/calib.yaml"))
        cams = [c["cam0"], c["cam1"]]
        T = [c["T_imu_cam0"], c["T_imu_cam1"]]
        q = c["imu"]
        n = dict(acc_n=q["accel_noise_density"], gyr_n=q["gyro_noise_density"],
                 acc_w=q["accel_random_walk"], gyr_w=q["gyro_random_walk"])
        max_depth, min_dist = 60.0, 30
    if a.rect:
        r = yaml.safe_load(open(a.rect))
        pin = dict(model="pinhole", resolution=[r["width"], r["height"]], intrinsics=[r["fx"], r["fy"], r["cx"], r["cy"]],
                   distortion=[0.0] * 4)
        cams = [pin, pin]
        T_r1 = np.eye(4); T_r1[0, 3] = r["baseline_m"]                  # right camera in the left rect frame
        T = [np.array(r["T_imu_rect"]), np.array(r["T_imu_rect"]) @ T_r1]
    w, h = cam_yaml(f"{a.out}/cam0.yaml", cams[0], "cam0")
    cam_yaml(f"{a.out}/cam1.yaml", cams[1], "cam1")
    L = ["%YAML:1.0", "imu: 1", "num_of_cam: 2", 'imu_topic: "/imu0"', 'image0_topic: "/cam0"', 'image1_topic: "/cam1"',
         f'output_path: "{a.result_dir or a.out}"', 'cam0_calib: "cam0.yaml"', 'cam1_calib: "cam1.yaml"',
         f"image_width: {w}", f"image_height: {h}", "estimate_extrinsic: 0"]
    L += mat("body_T_cam0", T[0]) + mat("body_T_cam1", T[1])
    L += ["multiple_thread: 0", "max_cnt: 150", f"min_dist: {min_dist}", "freq: 10", "F_threshold: 1.0",
          f"max_depth: {max_depth}", "show_track: 0", "show_image_feat_weight: 0", "flow_back: 1",
          # DynaVINS (VIODE stereo values); VINS-Fusion ignores these keys
          "dyna_on: true", "regularization_lambda: 2.0", "momentum_on: true", "momentum_lambda: 0.2",
          "alternating_converge: 0.9", "margin_feature_thresh: 0.1",
          "max_solver_time: 0.3", "max_num_iterations: 10", "keyframe_parallax: 10.0"]
    n = {k: NOISE_X * v for k, v in n.items()} if a.noise == "kalibr" else NOISE[a.noise]
    L += [f"{k}: {v:.8g}" for k, v in n.items()]
    L += ["g_norm: 9.81", "estimate_td: 0", "td: 0.0", "load_previous_pose_graph: 0",
          f'pose_graph_save_path: "{a.result_dir or a.out}/pose_graph/"', "save_image: 0"]
    open(f"{a.out}/config.yaml", "w").write("\n".join(L) + "\n")
    print(f"{a.rig}: {a.out}/config.yaml ({w}x{h}, {n})")


if __name__ == "__main__":
    main()
