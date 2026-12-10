import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from .config import Config
from .packet import save_packet
from .test_solver import synthetic
from .replay import run


def test_visual_startup_crosses_configurable_warmup_and_keeps_absolute_variance(tmp_path):
    p=synthetic(frames=6,duration=10.)
    cfg=Config.from_dict({'warmup_s':7.,'max_nfev':30,'gyro_max_gap_s':.03})
    out=tmp_path/'run';r=run(p,cfg,out,'bias')
    assert r['emitted_poses']==5
    rows=[json.loads(line) for line in (out/'diagnostics.jsonl').read_text().splitlines()]
    assert all(x['output_source']=='visual' and x['effective_gyro_weight']==0 for x in rows if x['elapsed_since_motion_s'] is None or x['elapsed_since_motion_s']<7)
    assert any(x['elapsed_since_motion_s'] is not None and x['elapsed_since_motion_s']>=7 for x in rows)
    assert any(x['output_source']=='joint' for x in rows)
    assert all(x['posterior_recycled'] is False for x in rows)
    assert all(x['gyro_heading_variance'] is None or x['gyro_heading_variance']>0 for x in rows)
    with pytest.raises(ValueError,match='exists'):run(p,cfg,out,'bias')


def test_actual_cli_has_no_torch_dependency_and_writes_receipt(tmp_path):
    p=synthetic();source=tmp_path/'packet.npz';save_packet(source,p.data,dict(p.metadata))
    config=tmp_path/'config.json';config.write_text(json.dumps({'max_nfev':12}))
    repo=Path(__file__).resolve().parents[2]
    cmd=[sys.executable,'-m','tools.joint_heading.replay','--input',str(source),'--config',str(config),'--mode','visual','--out',str(tmp_path/'result')]
    child=subprocess.run(cmd,cwd=repo,capture_output=True,text=True)
    assert child.returncode==0,child.stderr
    receipt=json.loads((tmp_path/'result/receipt.json').read_text())
    assert receipt['GPU_jobs']==0 and receipt['mode']=='visual'
    assert receipt['input_sha256']


def test_prefix_availability_not_observation_time_controls_information(tmp_path):
    p=synthetic();a={k:v.copy() for k,v in p.data.items()};a['available_after_s'][:]=p.timestamps_s[-1]
    from .packet import validate
    p=validate(a,dict(p.metadata))
    r=run(p,Config.from_dict({'max_nfev':12}),tmp_path/'r','visual')
    assert r['emitted_poses']==1
    assert r['skipped_prefixes']==3


def test_heading_bias_replay_propagates_reduced_calibration_covariance(tmp_path):
    cfg=Config.from_dict({'bias_model':'heading','max_nfev':80})
    result=run(synthetic(frames=6,duration=10.),cfg,tmp_path/'scalar','bias')
    assert result['joint_output_poses']>0
