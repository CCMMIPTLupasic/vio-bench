"""Compare online VIO encoder memory on the same frames in fresh CUDA processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
# (cuDNN autotune, encoder frames per call, channels-last convolution layout, CT3 width x height)
PROFILES = {
    'baseline': (1, 0, 0, 'native'),
    'no-tune': (0, 0, 0, 'native'),
    'chunk4': (0, 4, 0, 'native'),
    'chunk2': (0, 2, 0, 'native'),
    'chunk2-lk25': (0, 2, 0, 'native'),
    'chunk2-lk25-joint': (0, 2, 0, 'native'),
    'chunk4-layout': (0, 4, 1, 'native'),
    'chunk4-384x288': (0, 4, 0, '384x288'),
    'chunk4-320x240': (0, 4, 0, '320x240'),
}
NATIVE_LK_PROFILES = {'chunk2-lk25', 'chunk2-lk25-joint'}


def profile_environment(name, warmup, native_lk_h5, depth_policy):
    tune, chunk, layout, resolution = PROFILES[name]
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               VIO_ONLINE_CT3_RESOLUTION=resolution, VIO_ONLINE_CUDNN_AUTOTUNE=str(tune),
               VIO_ONLINE_FNET_CHUNK=str(chunk), VIO_ONLINE_FNET_CHANNELS_LAST=str(layout),
               VIO_ONLINE_VRAM_WARMUP_FRAMES=str(warmup), VIO_ONLINE_LK_GATE_VISUAL='0',
               VIO_ONLINE_LK_POLICY=depth_policy)
    env.pop('VIO_ONLINE_NATIVE_LK_H5', None)
    if name in NATIVE_LK_PROFILES:
        if native_lk_h5 is None:
            raise ValueError('Native LK profile requires HDF5 input')
        env['VIO_ONLINE_NATIVE_LK_H5'] = str(native_lk_h5.resolve())
        env['VIO_ONLINE_LK_GATE_VISUAL'] = str(int(name == 'chunk2-lk25-joint'))
    return env


def prepare_args(command, runner, out, frames, tracks):
    command = list(command)
    if command[1:2] != ['-u'] or not command[2].endswith('.py'):
        raise ValueError('Expected the archived python -u runner.py command')
    if (command[command.index('--tracker') + 1] != 'cotracker3' or
            command[command.index('--select') + 1] != 'superpoint'):
        raise ValueError('This comparison requires live SP/CT3 inference')
    command[2] = str(runner)
    command[command.index('--out') + 1] = str(out)
    if '--max-frames' in command:
        command[command.index('--max-frames') + 1] = str(frames)
    else:
        command.extend(['--max-frames', str(frames)])
    if '--save-front-cache' in command:
        command.remove('--save-front-cache')
    if tracks:
        command.append('--save-front-cache')
    return command


def compare_tracks(reference, candidate, frame_range=None):
    frames = sorted(p.name for p in reference.glob('frame_*.npz'))
    if not frames or frames != sorted(p.name for p in candidate.glob('frame_*.npz')):
        raise ValueError('Missing or mismatched track-cache frames')
    if frame_range is not None:
        start, end = frame_range
        frames = [f for f in frames if start <= int(Path(f).stem.split('_')[-1]) <= end]
    shifts = []
    query_differences = flips = visible = reference_visible = 0
    for frame in frames:
        with np.load(reference/frame) as a, np.load(candidate/frame) as b:
            ref_queries, alt_queries = a['queries'], b['queries']
            if ref_queries.shape != alt_queries.shape:
                raise ValueError(f'Incompatible query shapes at {frame}')
            same = np.all(ref_queries == alt_queries, axis=-1)
            query_differences += int(np.count_nonzero(~same))
            same = same[:, None, :]
            left, right = a['visibility'] > .5, b['visibility'] > .5
            if frame_range is not None:
                # CT3 forces a query to be visible at its own source timestamp.
                target = np.arange(left.shape[1])[None, :, None]
                same = same & (target != ref_queries[:, None, :, 0])
            reference_visible += int(np.count_nonzero(same & left))
            visible += int(np.count_nonzero(same & (left | right)))
            flips += int(np.count_nonzero(same & (left != right)))
            both = same & left & right
            if both.any():
                shifts.append(np.linalg.norm(a['tracks'][both] - b['tracks'][both], axis=-1))
    delta = np.concatenate(shifts) if shifts else []
    return dict(prediction_frames=len(frames), changed_query_slots=query_differences,
                reference_visible=reference_visible,
                reference_visibility_retained=len(delta)/reference_visible if reference_visible else None,
                common_visible=len(delta), visible_union=visible, visibility_flips=flips,
                p95_shift_px=float(np.percentile(delta, 95)) if len(delta) else None,
                max_shift_px=float(np.max(delta)) if len(delta) else None)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path, help='fixed755 directory on GPU host')
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    parser.add_argument('--case', default='m3ed')
    parser.add_argument('--base', type=Path, help='Override the archived base leap_stereo.py')
    parser.add_argument('--frames', type=int, default=80)
    parser.add_argument('--warmup', type=int, default=40)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=['baseline', 'no-tune', 'chunk4'])
    parser.add_argument('--native-lk-h5', type=Path, help='Original car_forest_tree_tunnel_data.h5 for LK profiles')
    parser.add_argument('--lk-depth-policy', choices=('all', 'missing-birth'), default='all',
                        help='Which repeated depth factors require LK confirmation')
    parser.add_argument('--tracks', action='store_true', help='Write raw measurement caches for quality comparison')
    parser.add_argument('--track-window-range', nargs=2, type=int, metavar=('FIRST', 'LAST'),
                        help='Also compare predictions in this inclusive range of track-cache frame IDs')
    parser.add_argument('--prepare-only', action='store_true', help='Generate and compile runners without CUDA')
    args = parser.parse_args()
    if not 0 < args.warmup < args.frames or args.frames < 12:
        parser.error('Need at least 12 frames and a warmup strictly inside the run')
    if len(set(args.profiles)) != len(args.profiles) or (args.tracks and len(args.profiles) < 2):
        parser.error('Use unique profiles and at least two for track comparisons')
    if args.track_window_range and (not args.tracks or not 0 <= args.track_window_range[0] <= args.track_window_range[1]):
        parser.error('--track-window-range requires --tracks and ordered nonnegative IDs')
    if NATIVE_LK_PROFILES.intersection(args.profiles):
        if args.case != 'm3ed' or args.native_lk_h5 is None or not args.native_lk_h5.is_file():
            parser.error('Native LK profiles require --case m3ed and a readable --native-lk-h5')
    elif args.native_lk_h5 or args.lk_depth_policy != 'all':
        parser.error('Native LK options require a chunk2-lk25 or chunk2-lk25-joint profile')
    reference = args.profiles[0]
    archive, out = args.archive.resolve(), args.out.resolve()
    plan = json.loads((archive/'source-plan.json').read_text())
    case = archive/f'{args.case}-case.json'
    original = json.loads((archive/f'{args.case}-full'/'command.json').read_text())
    base = (args.base or Path(plan['code_root'])/'methods/leapvo/leap_stereo.py').resolve()
    if not case.is_file() or not base.is_file():
        parser.error('Missing case or original leap_stereo.py')
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    failed = False
    for name in args.profiles:
        folder = out/name
        folder.mkdir()
        runner = folder/'leap_online.py'
        env = profile_environment(name, args.warmup, args.native_lk_h5, args.lk_depth_policy)
        paths = [HERE, base.parent, base.parents[2], plan['deps']]
        env['PYTHONPATH'] = os.pathsep.join([*(str(p) for p in paths), env.get('PYTHONPATH', '')])
        build = subprocess.check_output([sys.executable, str(HERE/'make_source.py'), str(base),
                                        str(runner), str(case)], env=env, text=True)
        compile(runner.read_text(), str(runner), 'exec')
        cmd = prepare_args(original, runner, folder/'vo', args.frames, args.tracks)
        write(folder/'command.json', cmd)
        result[name] = dict(build=json.loads(build), status='prepared')
        write(out/'summary.json', result)
        if args.prepare_only:
            continue
        print(f'Running {name} on {args.frames} frames', flush=True)
        with (folder/'process.log').open('w') as log:
            rc = subprocess.run(cmd, cwd=base.parents[2], env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        if rc:
            result[name].update(status='failed', returncode=rc)
            failed = True
        else:
            vo = folder/'vo'
            events = [json.loads(line) for line in (vo/'online/events.jsonl').read_text().splitlines()]
            if [e['frame'] for e in events] != list(range(args.frames)):
                raise ValueError(f'Incomplete camera timeline in {name}')
            mem = json.loads((vo/'stage_memory.json').read_text())
            result[name].update(status='done', peak_allocated_mib=mem['peak_allocated_mib'],
                                peak_reserved_mib=mem['peak_reserved_mib'], phases=mem['phases'],
                                warm_p95_ms=1000*float(np.percentile(
                                    [e['frame_compute_s'] for e in events[args.warmup:]], 95)))
            if name in NATIVE_LK_PROFILES:
                depth = json.loads((vo/'track_depth_summary.json').read_text())
                result[name]['lk_ba_row_counts'] = depth['native_lk_ba_row_counts']
                if name == 'chunk2-lk25-joint':
                    result[name]['lk_visual_row_counts'] = depth['native_lk_visual_row_counts']
            if args.tracks and name != reference and result[reference]['status'] == 'done':
                control = out/reference/'vo/track_cache'
                result[name]['track_reference'] = reference
                result[name]['tracks'] = compare_tracks(control, vo/'track_cache')
                if args.track_window_range:
                    segment = compare_tracks(control, vo/'track_cache', args.track_window_range)
                    result[name]['track_window_range'] = dict(ids=args.track_window_range, **segment)
        write(out/'summary.json', result)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
