"""Apply the M3ED scheduling policy to the standard LEAP RGB-D runtime."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

if __package__:
    from .prepare_fast_ba import GYRO, cache_cost, schedule, share_depth_maps
else:
    from prepare_fast_ba import GYRO, cache_cost, schedule, share_depth_maps


ONLINE_DEPTH = '5a1ae88ddaf598e0dd897b4eae1d8e6c746c6c6daa807ee6c6d812170ad107c4'
UPSTREAM = 'e7aa31c6539cb93943a6d8048d3316969975e0609ffdeb11ea6aa6988fb2494b'
ENTRY = '2fd8a1a41241e55db3410e15674adc89a45191a468039c2680e5b5724f041dd3'
WRAPPER = '''import importlib.abc
import importlib.util
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
runtime = Path({runtime!r})
sys.path.insert(0, str(runtime))
files = {files!r}


class FastModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in files:
            return importlib.util.spec_from_file_location(fullname, here/files[fullname])


sys.meta_path.insert(0, FastModules())
runpy.run_path(str({entry}), run_name="__main__")
'''


def calibrated_entry(source):
    """Apply Rosario triangulation downstream of the frozen image-track cache."""
    edits = [
        ('from rgbd_inputs import RGBDSequence, selected_rows',
         'from rgbd_inputs import selected_rows\n        from online_depth import OnlineDepthSequence as RGBDSequence'),
        ('a.rgbd_identity = dict(rgbd.identity, image_channels=a.image_channels)',
         'a.rgbd_identity = dict(rgbd.identity, image_channels=a.image_channels)\n'
         '        if a.rgbd_identity.pop("depth_geometry", None) != "rosario_sequence03_rectified_rays_v1":\n'
         '            raise ValueError("Expected calibrated Rosario depth")'),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError('Unexpected depth provider in LEAP entry point')
        source = source.replace(before, after)
    ast.parse(source)
    return source


def prepare(runtime, leap, out, between=0, stop_rejected=True, rosario_depth=None,
            validation_workers=1, reuse_depth=False):
    runtime, leap, out = (Path(p).resolve() for p in (runtime, leap, out))
    if out.exists() or any(parent in out.parents for parent in (runtime, leap)):
        raise ValueError("Choose a new directory outside the source runtime")
    if not 0 <= between <= 64:
        raise ValueError("Invalid intermediate iteration count")
    source = leap/'main/leapvo.py'
    gyro = runtime/'gyro_bias_ba.py'
    for f, digest in [(source, UPSTREAM), (gyro, GYRO), (runtime/'leap_stereo.py', ENTRY)]:
        if sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError('Unexpected standard runtime file ' + str(f))
    scheduled = schedule(source.read_text(), between, stop_rejected)
    cached = cache_cost(gyro.read_text())
    entry = 'runtime/"leap_stereo.py"'
    if rosario_depth is not None:
        depth_source = Path(rosario_depth).read_bytes()
        if sha256(depth_source).hexdigest() != ONLINE_DEPTH:
            raise ValueError('Unexpected depth calibration module')
        calibrated = calibrated_entry((runtime/'leap_stereo.py').read_text())
        entry = 'here/"calibrated.py"'
    if reuse_depth:
        shared = share_depth_maps(calibrated if rosario_depth is not None else
                                  (runtime/'leap_stereo.py').read_text())
        entry = 'here/"shared.py"'
    files = {"main.leapvo": "scheduled.py", "gyro_bias_ba": "cached_gyro.py"}
    if validation_workers != 1:
        if __package__:
            from .parallel_validation import parallel_source
        else:
            from parallel_validation import parallel_source
        provider = parallel_source(runtime/'rgbd_inputs.py', validation_workers)
        files["rgbd_inputs"] = "parallel_rgbd.py"
    out.mkdir(parents=True)
    if reuse_depth:
        (out/'shared.py').write_text(shared)
    if validation_workers != 1:
        (out/'parallel_rgbd.py').write_text(provider)
    if rosario_depth is not None:
        (out/'online_depth.py').write_bytes(depth_source)
        (out/'calibrated.py').write_text(calibrated)
        # Control uses the unmodified optimizer with the same depth provider.
        (out/'control.py').write_text(
            'import runpy, sys\nfrom pathlib import Path\n'
            f'sys.path.insert(0, {str(runtime)!r})\n'
            'runpy.run_path(str(Path(__file__).with_name("calibrated.py")), run_name="__main__")\n'
        )
    (out/'scheduled.py').write_text(scheduled)
    (out/'cached_gyro.py').write_text(cached)
    (out/'entry.py').write_text(WRAPPER.format(runtime=str(runtime), entry=entry, files=files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("leap", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--between", type=int, default=0)
    parser.add_argument("--rosario-depth", type=Path, help="Verified online_depth.py for Rosario")
    parser.add_argument("--reuse-depth", action="store_true",
                        help="Reuse up to four registered depth maps for tracked pixels")
    parser.add_argument("--validation-workers", type=int, default=1,
                        help="Parallel CPU checks before processing the RGB-D sequence")
    args = parser.parse_args()
    prepare(args.runtime, args.leap, args.out, args.between, rosario_depth=args.rosario_depth,
            validation_workers=args.validation_workers, reuse_depth=args.reuse_depth)
