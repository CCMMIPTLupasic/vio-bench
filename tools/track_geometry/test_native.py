import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from tools.track_geometry.native import NativeBank,save_native_bank


def bank_fixture(tmp_path):
    capture=tmp_path/'capture';(capture/'track_cache').mkdir(parents=True);(capture/'query_points').mkdir()
    for name in ['track_cache/manifest.json','query_points/manifest.json','track_cache/frame_000004.npz','query_points/frame_000000.npz','traj_tum.txt','run_stats.json']:
        (capture/name).write_bytes(b'original measurement identity')
    metadata=dict(schema='vio-bench.native-track-geometry.v1',patches=100,
        scope='offline frozen cross-fit weights; baseline seed can contain full-route context',
        source_capture_files={str(p.relative_to(capture)):hashlib.sha256(p.read_bytes()).hexdigest() for p in capture.rglob('*') if p.is_file()},
        available_after_s=4.,GT_inputs=False)
    arrays=dict(point_ids=np.array([4,4]),obs_frame=np.array([2,3]),raw_uv=np.array([[10.,20.],[11.,22.]]),
        multiview=np.array([.2,.7]),gyro=np.array([.6,.1]),combined=np.array([.2,.1]))
    path=tmp_path/'bank.npz';save_native_bank(path,metadata,arrays)
    return capture,path


def test_native_bank_requires_offline_ack_and_exact_capture_identity(tmp_path):
    capture,path=bank_fixture(tmp_path)
    with pytest.raises(ValueError,match='offline'):
        NativeBank(path,capture,'combined',offline=False)
    bank=NativeBank(path,capture,'combined',offline=True)
    result=bank.lookup(np.array([4,4]),np.array([0,0]),np.array([2,3]),np.array([[10.,20.],[11.,22.]]))
    np.testing.assert_equal(result,[.2,.1])
    (capture/'track_cache/frame_000004.npz').write_bytes(b'changed measurement')
    with pytest.raises(ValueError,match='identity'):
        NativeBank(path,capture,'combined',offline=True)


def test_native_bank_never_reweights_queries_changed_pixels_or_unknown_rows(tmp_path):
    capture,path=bank_fixture(tmp_path);bank=NativeBank(path,capture,'multiview',offline=True)
    uv=np.array([[10.,20.],[11.5,22.],[0.,0.],[8.,8.]])
    original=uv.copy()
    q=bank.lookup(np.array([4,4,4,9]),np.array([0,0,0,0]),np.array([2,3,0,2]),uv)
    np.testing.assert_equal(q,[.2,1.,1.,1.]);np.testing.assert_equal(uv,original)
    assert bank.summary['coordinate_mismatch_rows']==1
    assert bank.summary['query_rows']==1
    assert bank.summary['unknown_rows']==1
    with pytest.raises(ValueError,match='source'):
        bank.lookup(np.array([4]),np.array([1]),np.array([2]),np.array([[10.,20.]]))


def test_control_bank_is_exactly_neutral_and_duplicate_association_is_rejected(tmp_path):
    capture,path=bank_fixture(tmp_path);bank=NativeBank(path,capture,'control',offline=True)
    q=bank.lookup(np.array([4]),np.array([0]),np.array([2]),np.array([[10.,20.]]))
    np.testing.assert_equal(q,np.ones(1))
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata_json']));arrays={k:z[k].copy() for k in z.files if k!='metadata_json'}
    arrays['obs_frame'][:]=2
    with pytest.raises(ValueError,match='Duplicate'):
        save_native_bank(tmp_path/'bad.npz',meta,arrays)
