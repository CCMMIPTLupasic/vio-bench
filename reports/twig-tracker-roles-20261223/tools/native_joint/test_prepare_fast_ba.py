import ast
import zipfile
from pathlib import Path

import pytest

from .prepare_fast_ba import budget, cache_cost, prepare
from .prepare import prepare as clock
from .prepare_revision import prepare as revision


def test_iterations_preserve_startup_and_new_measurements():
    assert [budget(n, 12, 2, 4, 0) for n in range(12, 18)] == [4, 4, 0, 4, 0, 4]
    assert [budget(n, 12, 2, 4, 1) for n in range(12, 18)] == [4, 4, 1, 4, 1, 4]
    assert budget(12, 12, 2, 8, 0) == 8
    for value in (-1, 5):
        with pytest.raises(ValueError):
            budget(15, 12, 2, 4, value)


def test_diagnostics_do_not_repeat_projections_or_reuse_an_old_window():
    source = '''class Model:
    def solve(self, calls, state):
        def visual_cost(alpha):
            calls.append(alpha)
            return state+alpha
        return [visual_cost(x) for x in (0., 1., .5, 0., .5)]
'''
    scope = {}
    exec(cache_cost(source), scope)
    model = scope['Model']()
    calls = []
    for state in [0, 4]:
        assert model.solve(calls, state) == [state+x for x in (0., 1., .5, 0., .5)]
    assert calls == [0., 1., .5]*2


def test_prepare_new_directory_from_frozen_sources(tmp_path):
    here = Path(__file__).parent
    with zipfile.ZipFile(here/'reference-runtime-20261211.zip') as archive:
        archive.extractall(tmp_path/'original')
    with zipfile.ZipFile(here/'reference-live-late-20261208.zip') as archive:
        archive.extractall(tmp_path/'frozen')
    src = tmp_path/'frozen/late-source'
    clock(tmp_path/'original/runtime', tmp_path/'clock')
    revision(tmp_path/'clock', tmp_path/'backend')
    gyro = Path('code/methods/leapvo/gyro_bias_ba.py')
    (src/gyro).parent.mkdir(exist_ok=True, parents=True)
    (src/gyro).write_bytes((tmp_path/'backend/gyro_bias_ba.py').read_bytes())
    original = (src/'leapvo-controlled.py').read_bytes()
    out = tmp_path/'fast'
    prepare(src, out, between=0, stop_rejected=True)
    assert 'lru_cache(maxsize=12)' in (out/gyro).read_text()
    assert original == (src/'leapvo-controlled.py').read_bytes()
    patched = (out/'leapvo-controlled.py').read_text()
    ast.parse(patched)
    assert 'steps = budget(' in patched and 'model.step_alpha == 0.0' in patched
    with pytest.raises(ValueError):
        prepare(src, out)
    with pytest.raises(ValueError):
        prepare(out, tmp_path/'duplicate')
