"""Write a small idealized CPU fixture, never a dataset accuracy benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .packet import save_packet


def make_arrays():
    rng = np.random.default_rng(16)
    times = np.linspace(0., 12., 9)
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, 3] = np.column_stack([.15*times, .01*times, np.zeros(len(times))])
    poses[:, :3, :3] = Rotation.from_rotvec(np.column_stack([
        np.zeros(len(times)), np.zeros(len(times)), .01*times+.002*times**2])).as_matrix()
    points = rng.uniform([-2., -1., 5.], [2., 1., 9.], (12, 3))
    frames, uv, rho = [], [], []
    for frame, pose in enumerate(poses):
        local = (points-pose[:3, 3]) @ pose[:3, :3]
        frames.extend([frame]*len(points))
        uv.extend(local[:, :2]/local[:, 2, None]*200.+[160., 120.])
        rho.extend(1./local[:, 2])
    frames = np.asarray(frames)
    imu_time = np.arange(0., 12.005, .005)
    # Samples are held until the next sample. Midpoint rates integrate the
    # quadratic angle exactly on this synthetic grid, plus injected bias/gain.
    omega = np.zeros((len(imu_time), 3))
    omega[:, 2] = 1.02*(.01+.004*(imu_time+.0025))+.003
    arrays = dict(timestamps_s=times, seed_Twc=poses,
        intrinsics=np.array([[200., 0, 160.], [0, 200., 120.], [0, 0, 1.]]),
        obs_frame=frames, point_ids=np.tile(np.arange(len(points)), len(times)),
        uv=np.asarray(uv), rho=np.asarray(rho), rho_precision=np.full(len(frames), 1e5),
        is_query=frames == 0, available_after_s=times[frames],
        confidence=np.where(frames == 0, np.nan, .9),
        gyro_timestamps_s=imu_time, gyro_omega_rad_s=omega)
    metadata = dict(schema='vio-bench.joint-heading.v1', pose_frame='camera',
        T_body_camera=np.eye(4).tolist(), up_world=[0, 0, 1], forward_body=[1, 0, 0],
        seed_provenance='idealized synthetic exact camera poses; not measured accuracy',
        confidence_provenance='synthetic constant score; not calibrated')
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    arrays, metadata = make_arrays()
    save_packet(Path(args.out), arrays, metadata)
    print(json.dumps(dict(output=args.out, frames=len(arrays['timestamps_s']), synthetic=True)))


if __name__ == '__main__':
    main()
