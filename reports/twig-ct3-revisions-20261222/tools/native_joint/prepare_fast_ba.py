"""Prepare a separate copy of the M3ED late runtime with a configurable BA budget."""
import argparse
import ast
import hashlib
from pathlib import Path
import shutil


CONTROLLED = '8e9a92124d37ca195ab31445e6ed06bae9ef9ea16bd2726a6093b4c710f79dbc'
GYRO = 'e5d990344d0b49c6b2eda224a1b9d4f61ed3fcf218917ad181c108e7aa3d4882'


def budget(n, init, stride, iterations, between):
    """Keep the original initialization loop and optimize every incoming track packet."""
    if not (1 <= iterations <= 64 and 0 <= between <= iterations and stride >= 1):
        raise ValueError("Invalid BA budget")
    return iterations if n <= init or (n-1) % stride == 0 else between


def _replace(source, marker, replacement):
    if source.count(marker) != 1:
        raise ValueError("Unexpected source around " + marker)
    return source.replace(marker, replacement)


def cache_cost(source):
    # The diagnostic calls at the end of solve use exactly the two step lengths
    # already evaluated by the nonlinear line search. Never cache across solves.
    source = _replace(source, '        def visual_cost(alpha):',
                      '''        from functools import lru_cache
        @lru_cache(maxsize=12)
        def visual_cost(alpha):''')
    ast.parse(source)
    return source


def schedule(source, between, stop_rejected):
    import inspect
    source = _replace(source, 'import os\n\nos.environ',
                      'import os\n\n'+inspect.getsource(budget)+'\nos.environ')
    if between is not None:
        source = _replace(source, '        for itr in range(self.cfg.slam.ITER):',
                          f'''        steps = budget(self.n, self.cfg.slam.num_init, self.kf_stride,
                       self.cfg.slam.ITER, {int(between)})
        for itr in range(steps):''')
    if stop_rejected:
        source = _replace(source, '        # for keeping the same memory -> viewer works',
                          '''            model = getattr(self, "joint_revision_model", None)
            if model is not None and model.step_alpha == 0.0:
                break

        # for keeping the same memory -> viewer works''')
    ast.parse(source)
    return source


def share_depth_maps(source, *, late=False):
    """Pass the loaded frame to the tracked-depth reader on the main thread.

    The standard producer loads k+1 concurrently. The late path loads k only.
    TrackedDepth keeps its original LRU and fallback for older frames.
    """
    frame_read = '        L, invd, prior_gate = ' + ('load(k)' if late else 'nxt.result()')
    edits = [
        ('        def tracked_depth_map(frame):',
         '''        from collections import OrderedDict
        recent_depth = OrderedDict()
        depth_reuse = dict(hits=0, misses=0)

        def tracked_depth_map(frame):'''),
        ('            return rgbd.load(int(stamp), name)',
         '''            if frame in recent_depth:
                depth_reuse["hits"] += 1
                return recent_depth.pop(frame)
            depth_reuse["misses"] += 1
            return rgbd.load(int(stamp), name)'''),
        (frame_read, frame_read + '''
        if (a.rgbd_depth_observations == 'tracked' and a.depth_source == 'registered'
                and invd is not None and prior_gate is not None):
            recent_depth[k] = (invd, prior_gate)
            while len(recent_depth) > 4:
                recent_depth.popitem(last=False)'''),
        ('                   rgbd_preflight=rgbd_preflight,',
         '''                   rgbd_preflight=rgbd_preflight,
                   depth_reuse=depth_reuse if a.rgbd_depth_observations == 'tracked' else None,'''),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError('Unexpected depth handoff location')
        source = source.replace(before, after)
    ast.parse(source)
    return source


def prepare(source, out, between=None, stop_rejected=False, reuse_depth=False):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists() or source in out.parents:
        raise ValueError("Choose a new directory outside the source runtime")
    if between is not None and not 0 <= between <= 64:
        raise ValueError("Invalid number of intermediate steps")
    gyro = Path('code/methods/leapvo/gyro_bias_ba.py')
    controlled = Path('leapvo-controlled.py')
    for f, digest in [(gyro, GYRO), (controlled, CONTROLLED)]:
        if hashlib.sha256((source/f).read_bytes()).hexdigest() != digest:
            raise ValueError('Unexpected late runtime file ' + str(f))
    g = cache_cost((source/gyro).read_text())
    c = schedule((source/controlled).read_text(), between, stop_rejected)
    if reuse_depth:
        entry = (source/'late-entry.py').read_bytes()
        if hashlib.sha256(entry).hexdigest() != 'a0b96bd7e3d2d0a7e637ba96a456e240a7c5b57c90eec1ea87eef595e275de52':
            raise ValueError('Unexpected late RGB-D entry')
        shared = share_depth_maps(entry.decode(), late=True)
    shutil.copytree(source, out, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
    if reuse_depth:
        (out/'late-entry.py').write_text(shared)
    (out/gyro).write_text(g)
    (out/controlled).write_text(c)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--between", type=int)
    parser.add_argument("--stop-rejected", action="store_true")
    parser.add_argument("--reuse-depth", action="store_true",
                        help="Pass current depth to the tracker without reading ahead")
    args = parser.parse_args()
    prepare(args.source, args.out, args.between, args.stop_rejected, args.reuse_depth)
