"""Independent checks of original emitted streams, not wrapper success flags."""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
D = R / 'results/depth-research-2h-20261205'


def rigid_rmse(est, gt):
    x, y = est - est.mean(0), gt - gt.mean(0)
    u, _, v = np.linalg.svd(x.T @ y)
    q = u @ np.diag([1., 1., np.linalg.det(u @ v)]) @ v
    return float(np.sqrt(np.mean(np.sum((x @ q - y) ** 2, axis=1))))


def build():
    checked = []
    for path in sorted((D / 'gpu/jobs').glob('*/*/full/result.json')):
        out = path.parent
        r = json.loads(path.read_text())
        events = [json.loads(s) for s in (out / 'online/events.jsonl').read_text().splitlines()]
        gyro = [json.loads(s) for s in (out / 'gyro_online/events.jsonl').read_text().splitlines()]
        assert len(events) == r['processed_frames']
        assert [e['frame'] for e in events] == list(range(len(events)))
        assert all(e['max_camera_frame_used'] == e['frame'] and e['IMU_samples_read'] == 0 for e in events)
        assert all(e['max_camera_frame_used'] == e['frame'] for e in gyro)
        assert all(e['max_imu_time_used_s'] is None or e['max_imu_time_used_s'] <= e['timestamp_s'] + 1e-7 for e in gyro)
        assert np.all(np.diff([e['timestamp_s'] for e in events]) > 0)
        stats = json.loads((out / 'run_stats.json').read_text())
        assert stats['frontend']['tracker_calls'] == 0 and stats['frontend']['cache_reads'] > 0
        if r['variant'].endswith('_retry'):
            seed=int(r['variant'].split('_seed')[1].split('_')[0])
            assert stats['frontend']['BA_initial_depth_seed']==seed
            cache=json.loads((out/'cache_noise_ablation.json').read_text())
            assert cache['requested_identity']['seed']==0 and cache['requested_identity']['initial_depth_seed']==0
            original=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia/all/full/cache_noise_ablation.json'
            assert cache==json.loads(original.read_text()), 'Numerical sensitivity must not alter any cached-input identity'
        traj = np.loadtxt(out / 'gyro_online/heading/traj_tum.txt', ndmin=2)
        assert len(traj) == r['gyro_summary']['emitted_frames']
        assert np.isfinite(traj).all() and np.all(np.diff(traj[:, 0]) > 0)
        quat_error = float(np.max(np.abs(np.linalg.norm(traj[:, 4:8], axis=1) - 1)))
        assert quat_error < 2e-6
        name = 'common_gt_aligned.txt' if r['case'] == 'park' else 'matched_position_eval.txt'
        matched = np.loadtxt(out / 'gyro_online/heading' / name, ndmin=2)
        ape = rigid_rmse(matched[:, 1:4], matched[:, 4:7])
        expected = r['methods']['heading']['common_gt_ape_se3_m']
        assert abs(ape - expected) < 2e-5, (path, ape, expected)
        assert len(matched) == r['methods']['heading']['common_gt_used']
        checked.append(dict(case=r['case'], variant=r['variant'], frames=len(events),
                            emitted=len(traj), matched_GT=len(matched), APE_recomputed_m=ape,
                            APE_difference_m=ape-expected, quaternion_max_norm_error=quat_error,
                            tracker_calls=stats['frontend']['tracker_calls'], cache_reads=stats['frontend']['cache_reads'],
                            camera_prefix_checked=True, gyro_past_only_checked=True))
    result = dict(checked_fulls=len(checked), checks=checked,
                  limitation='Independent check of logged emission/time bounds and positional evaluation; not a formal proof of every internal data dependency.')
    (D / 'independent-validation.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
