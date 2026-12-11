import json
import numpy as np
import pytest
from tools.joint_heading.test_solver import synthetic
from tools.joint_heading.packet import load_packet,validate
from tools.joint_heading.config import Config
from tools.track_geometry.run import run
from tools.track_geometry.policy import Policy


def test_offline_driver_saves_original_and_associated_variants_without_gt(tmp_path):
    p=synthetic();out=tmp_path/'run'
    result=run(p,Config(),out,Policy(ransac_trials=8),methods=('gyro',),replay=False)
    assert result['fits']=={} and (out/'scores.npz').is_file()
    assert json.loads((out/'complete.json').read_text())['replay_finished'] is False
    original=load_packet(out/'baseline.npz');weighted=load_packet(out/'gyro.npz')
    for key in p.data:np.testing.assert_equal(original.data[key],p.data[key])
    np.testing.assert_equal(weighted.uv,p.uv)
    assert json.loads((out/'protocol.json').read_text())['GT_inputs'] is False
    with pytest.raises(ValueError,match='New output'):
        run(p,Config(),out,replay=False)


def test_driver_rejects_future_admitted_measurements_before_creating_output(tmp_path):
    p=synthetic();data={k:v.copy() for k,v in p.data.items()};data['available_after_s'][-1]=p.timestamps_s[-1]+1
    future=validate(data,dict(p.metadata));out=tmp_path/'future'
    with pytest.raises(ValueError,match='Future observations'):
        run(future,Config(),out,replay=False)
    assert not out.exists()
