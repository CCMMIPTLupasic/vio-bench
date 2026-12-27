"""Cross-stage I/O must not change clocks, map contents or failure handling."""
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from .prepare_fast_ba import share_depth_maps
from .run_course import checked_trajectory, translation_job
from .run_landmarks import depth_reader


@pytest.mark.parametrize("late", [False, True])
def test_frame_handoff_and_fallback(late):
    with zipfile.ZipFile(Path(__file__).with_name('reference-runtime-20261211.zip')) as z:
        source = z.read('runtime/leap_stereo.py').decode()
    if late:
        source = source.replace("L, invd, prior_gate = nxt.result()", "L, invd, prior_gate = load(k)")
    tree = ast.parse(share_depth_maps(source, late=late))
    handoff, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
                and any(isinstance(n, ast.Name) and n.id == 'recent_depth' for n in ast.walk(node.test))
                and any(isinstance(n, ast.Return) for n in node.body))
    loader, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name == 'tracked_depth_map')
    assert handoff in loader.body
    put, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
            and any(isinstance(n, ast.While) for n in node.body)
            and 'prior_gate' in ast.unparse(node.test))
    from collections import OrderedDict
    calls = []

    def load(stamp, name):
        calls.append(stamp)
        return stamp, name

    env = dict(a=SimpleNamespace(rgbd_depth_observations='tracked', depth_source='registered'),
               rgbd=SimpleNamespace(load=load), rows=[(k, str(k)) for k in range(8)],
               recent_depth=OrderedDict(), depth_reuse=dict(hits=0, misses=0))
    exec(compile(ast.Module(body=[loader], type_ignores=[]), 'load', 'exec'), env)
    step = compile(ast.Module(body=[put], type_ignores=[]), 'put', 'exec')
    for k in range(8):
        env.update(k=k, invd=k, prior_gate=str(k))
        exec(step, env)
        assert len(env['recent_depth']) <= 4
    get = env['tracked_depth_map']
    assert [get(i) for i in [3, 5, 6, 4, 7, 7]] == [(i, str(i)) for i in [3, 5, 6, 4, 7, 7]]
    assert calls == [3, 7]
    assert env['depth_reuse'] == dict(hits=4, misses=2)
    with pytest.raises(ValueError):
        get(-1)
    with pytest.raises(ValueError):
        share_depth_maps('')


def test_depth_reader_preserves_order_and_raises_on_consumption():
    rows = [(i, str(i)) for i in range(45)]
    calls = []

    def read(stamp, name):
        calls.append(stamp)
        if stamp == 40:
            raise ValueError('bad depth')
        return stamp, name

    seq = SimpleNamespace(rows=rows, load=read)
    with ThreadPoolExecutor(2) as pool:
        maps = depth_reader(seq, 41, pool)
        assert maps(0) == rows[0]
        assert all(i < 4 for i in calls)
        for k in range(40):
            assert maps(k) == rows[k]
            if k:
                assert maps(k-1) == rows[k-1]
        with pytest.raises(ValueError, match='bad depth'):
            maps(40)
        with pytest.raises(IndexError):
            maps(41)
    assert sorted(calls) == list(range(41))


@pytest.mark.parametrize('bad', ['time', 'nan', 'length'])
def test_projected_poses_are_checked_before_heading(bad):
    a = np.eye(8)[:3]
    a[:, 0] = np.arange(3)
    b = a.copy()
    assert checked_trajectory(a, b) is b
    if bad == 'time':
        b[1, 0] += .01
    elif bad == 'nan':
        b[0, 3] = np.nan
    else:
        b = b[:-1]
    with pytest.raises(ValueError):
        checked_trajectory(a, b)


def test_failed_projection_cannot_reuse_stale_file(tmp_path):
    np.savetxt(tmp_path/'traj_tum.txt', np.eye(8))
    with translation_job(tmp_path/'missing', 'park', tmp_path/'native', tmp_path) as get:
        with pytest.raises(subprocess.CalledProcessError):
            get()
