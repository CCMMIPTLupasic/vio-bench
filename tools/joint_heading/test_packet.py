import json
import numpy as np
import pytest
from .packet import load_packet, save_packet, validate


def arrays():
    return dict(timestamps_s=np.array([0.,1.]),intrinsics=np.eye(3),seed_Twc=np.tile(np.eye(4),(2,1,1)),
        obs_frame=np.array([0,1]),point_ids=np.array([9,9]),uv=np.array([[0.,0.],[.1,0.]]),
        rho=np.array([0.,.2]),rho_precision=np.array([0.,100.]),is_query=np.array([True,False]),
        available_after_s=np.array([0.,1.]),confidence=np.array([np.nan,.8]),
        gyro_timestamps_s=np.array([0.,.5,1.]),gyro_omega_rad_s=np.zeros((3,3)))


def metadata():return dict(schema='vio-bench.joint-heading.v1',pose_frame='camera',T_body_camera=np.eye(4).tolist(),up_world=[0,0,1],forward_body=[1,0,0],seed_provenance='synthetic',confidence_provenance='synthetic')


def test_roundtrip_is_immutable_and_preserves_no_birth_depth(tmp_path):
    p=tmp_path/'packet.npz';save_packet(p,arrays(),metadata());packet=load_packet(p)
    assert packet.rho_precision[0]==0
    with pytest.raises(ValueError):packet.uv[0,0]=2
    assert packet.metadata['pose_frame']=='camera'
    with pytest.raises(ValueError,match='exists'):save_packet(p,arrays(),metadata())


def test_integer_identity_seeds_are_normalized_before_float_pose_updates():
    a=arrays();a['seed_Twc']=a['seed_Twc'].astype(np.int64)
    p=validate(a,metadata())
    assert p.seed_Twc.dtype.kind=='f'


@pytest.mark.parametrize('change',[lambda a:a.update(obs_frame=np.array([0,0])),lambda a:a.update(available_after_s=np.array([0.,.5])),lambda a:a.update(rho_precision=np.array([-1.,100.])),lambda a:a.update(timestamps_s=np.array([1.,0.])),lambda a:a.update(seed_Twc=np.zeros((2,4,4)))])
def test_invalid_packet_fails_before_optimization(tmp_path,change):
    a=arrays();change(a);p=tmp_path/'bad.npz'
    np.savez(p,**a,metadata_json=np.array(json.dumps(metadata())))
    with pytest.raises(ValueError):load_packet(p)


def test_gt_arrays_are_rejected_not_silently_consumed(tmp_path):
    a=arrays();a['gt_pose']=np.eye(4);p=tmp_path/'bad.npz'
    np.savez(p,**a,metadata_json=np.array(json.dumps(metadata())))
    with pytest.raises(ValueError,match='unknown|Unknown'):load_packet(p)


def test_prefix_uses_measurement_availability_and_retains_source_query(tmp_path):
    a=arrays();a['available_after_s'][0]=1.
    p=tmp_path/'packet.npz';save_packet(p,a,metadata());packet=load_packet(p)
    assert len(packet.prefix(0).uv)==0
    assert len(packet.prefix(1).uv)==2
