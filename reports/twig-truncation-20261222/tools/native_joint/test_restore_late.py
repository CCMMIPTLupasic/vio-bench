import json,zipfile
from pathlib import Path
import pytest
from tools.native_joint.restore_late import prepare_late


def test_original_visual_backbone_and_corrected_joint_clock_rebuild(tmp_path):
    here=Path(__file__).parent
    with zipfile.ZipFile(here/'reference-runtime-20261211.zip') as z:z.extractall(tmp_path/'backend')
    with zipfile.ZipFile(here/'reference-live-late-20261208.zip') as z:z.extractall(tmp_path/'frozen')
    receipt=prepare_late(tmp_path/'backend/runtime',tmp_path/'frozen',tmp_path/'prepared')
    assert receipt['frozen_visual_source_verified'] is True
    assert (tmp_path/'prepared/online_depth.py').read_bytes()==(tmp_path/'frozen/online_depth.py').read_bytes()
    code=(tmp_path/'prepared/late-entry.py').read_text()
    assert code.count('retained_camera_times(slam,n+fixedp)')==2
    assert (tmp_path/'prepared/leapvo-controlled.py').read_bytes()==(tmp_path/'frozen/late-source/leapvo-controlled.py').read_bytes()
    assert (tmp_path/'prepared/code/methods/leapvo/gyro_bias_ba.py').read_bytes()==(tmp_path/'backend/runtime/gyro_bias_ba.py').read_bytes()
    with pytest.raises(ValueError):prepare_late(tmp_path/'backend/runtime',tmp_path/'frozen',tmp_path/'prepared')
    source=tmp_path/'frozen/late-source/leapvo-controlled.py';source.write_text(source.read_text()+'\n# changed\n')
    with pytest.raises(ValueError,match='Frozen source'):prepare_late(tmp_path/'backend/runtime',tmp_path/'frozen',tmp_path/'rejected')
