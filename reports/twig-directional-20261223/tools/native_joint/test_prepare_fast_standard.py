"""Standard LEAP wrapper must preserve startup, cached inputs and module isolation."""
from pathlib import Path
import hashlib
import subprocess
import sys
import zipfile

import pytest

from . import prepare_fast_standard as fast
from .prepare import prepare as clock
from .prepare_revision import prepare as revision


def test_standard_entry(tmp_path, monkeypatch):
    here = Path(__file__).parent
    with zipfile.ZipFile(here/'reference-runtime-20261211.zip') as archive:
        archive.extractall(tmp_path/'original')
    clock(tmp_path/'original/runtime', tmp_path/'clock')
    runtime = tmp_path/'runtime'
    revision(tmp_path/'clock', runtime)
    leap = tmp_path/'leap'
    (leap/'main').mkdir(parents=True)
    (leap/'main/__init__.py').write_text('')
    controlled = leap/'main/leapvo.py'
    source = '''import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

def update(self):
        count = 0
        for itr in range(self.cfg.slam.ITER):
            count += 1

        # for keeping the same memory -> viewer works
        return count
'''
    controlled.write_text(source)
    entry = runtime/'leap_stereo.py'
    entry.write_text('''import sys
from types import SimpleNamespace as NS
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import main.leapvo as lv
from importlib.util import find_spec
assert Path(find_spec("gyro_bias_ba").origin).name == "cached_gyro.py"
slam=NS(cfg=NS(slam=NS(ITER=4, num_init=12)), kf_stride=2)
for n, expected in ((12,4), (13,4), (14,0), (15,4)):
    slam.n = n
    assert lv.update(slam) == expected
slam.joint_revision_model=NS(step_alpha=0.)
assert lv.update(slam) == 1
''')
    out = tmp_path/'fast'
    with pytest.raises(ValueError, match='Unexpected standard'):
        fast.prepare(runtime, leap, out)
    assert not out.exists()
    monkeypatch.setattr(fast, 'UPSTREAM', hashlib.sha256(controlled.read_bytes()).hexdigest())
    monkeypatch.setattr(fast, 'ENTRY', hashlib.sha256(entry.read_bytes()).hexdigest())
    fast.prepare(runtime, leap, out)
    subprocess.run([sys.executable, str(out/'entry.py'), str(leap)], check=True)
    assert controlled.read_text() == source
    with pytest.raises(ValueError, match='new directory'):
        fast.prepare(runtime, leap, out)


@pytest.mark.parametrize('bad', [-1, 65])
def test_bad_intermediate_budget(tmp_path, bad):
    with pytest.raises(ValueError, match='iteration'):
        fast.prepare(tmp_path/'runtime', tmp_path/'leap', tmp_path/'out', bad)


def test_rosario_corrects_depth_without_relabelling_cached_tracks():
    from types import SimpleNamespace
    source = '''def build(a, rgbd):
        from rgbd_inputs import RGBDSequence, selected_rows
        a.rgbd_identity = dict(rgbd.identity, image_channels=a.image_channels)
        return RGBDSequence, rgbd.identity
'''
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, 'rgbd_inputs', SimpleNamespace(selected_rows=None))
        patch.setitem(sys.modules, 'online_depth', SimpleNamespace(OnlineDepthSequence='corrected'))
        scope = {}
        exec(fast.calibrated_entry(source), scope)
        args = SimpleNamespace(image_channels='gray')
        provider = SimpleNamespace(identity={'manifest_sha256': 'raw', 'depth_geometry': 'rosario_sequence03_rectified_rays_v1'})
        name, stored = scope['build'](args, provider)
        assert name == 'corrected' and stored['depth_geometry'] == 'rosario_sequence03_rectified_rays_v1'
        assert args.rgbd_identity == {'manifest_sha256': 'raw', 'image_channels': 'gray'}
        with pytest.raises(ValueError, match='Rosario'):
            scope['build'](args, SimpleNamespace(identity={'depth_geometry': 'other'}))
