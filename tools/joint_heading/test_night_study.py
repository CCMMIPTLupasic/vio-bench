import json
import pytest
import numpy as np
from .night_study import generate,run_batch,run_trial


def test_cpu_worker_time_limit_is_explicit_and_creates_receipt(tmp_path):
    r=run_batch(tmp_path,seeds=2,max_seconds=0.)
    assert r['state']=='time_limit' and r['completed']==0
    assert json.loads((tmp_path/'complete.json').read_text())==r


def test_resume_checks_code_and_protocol_and_preserves_completed_work(tmp_path):
    r=run_batch(tmp_path,seeds=1,max_seconds=60.,n=20)
    assert r['state']=='complete' and r['completed']==6
    first=(tmp_path/'trials/0000-matched.json').read_bytes()
    assert run_batch(tmp_path,seeds=1,max_seconds=60.,n=20)['completed']==6
    assert (tmp_path/'trials/0000-matched.json').read_bytes()==first
    with pytest.raises(ValueError,match='mismatch'):run_batch(tmp_path,seeds=2,max_seconds=60.,n=20)


def test_trials_reproducible_and_quality_not_invented_for_real_data():
    a,ta=generate('matched',12);b,tb=generate('matched',12)
    for key in a:np.testing.assert_equal(a[key],b[key])
    assert 'heading' not in a and 'bias' not in a and set(ta)=={'heading','bias','gain'}
    r=run_trial('gyro_only',0,n=20)
    assert len(r['models'])==7 and all('success' in x for x in r['models'])
    _,truth=generate('visual_only',0)
    assert truth['gain']==0. and not truth['bias'].any()
