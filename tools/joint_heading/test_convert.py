import json
from pathlib import Path
import numpy as np
import pytest
from .convert_saved import convert
from .packet import load_packet


def saved(root):
    q=np.array([[0,50,50],[0,60,50]],float);tracks=np.array([q[:,1:],q[:,1:]-[1,0]])
    data=dict(K=np.array([[100,0,50],[0,100,50],[0,0,1.]]),fb=np.array(10.),w2_query=q,w2_tracks=tracks,w2_visible=np.ones((2,2),bool),w2_valid_query=np.ones(2,bool),w2_source_rho=np.array([0.,.2]),w2_source_precision=np.array([0.,100]),w2_target_rho=np.full((2,2),.2),w2_target_precision=np.ones((2,2))*100,w2_timestamps=np.array([.5,1.]),w2_rotations=np.full((2,3,3),999.))
    np.savez(root/'method-input.npz',**data)
    np.savetxt(root/'visual.tum',[[.5,0,0,0,0,0,0,1],[1,.1,0,0,0,0,0,1]])
    np.savetxt(root/'imu.csv',np.column_stack([np.arange(0,1.01,.01)*1e9,np.zeros((101,3))]),delimiter=',')
    (root/'imu-sidecar.json').write_text(json.dumps({'T_imu_cam':np.eye(4).tolist(),'gyro_bias_rad_s':[0,0,0],'gyro_density':.001,'max_gap_s':.03,'time_offset_s':0,'gyro_bias_sigma':.01,'noise':{'gyro_bias_walk':.0001}}))


def test_saved_converter_preserves_missing_depth_and_excludes_packet_rotations(tmp_path):
    saved(tmp_path);out=tmp_path/'new.npz'
    with pytest.raises(ValueError,match='confidence'):convert(tmp_path,2,out,[0,1,0],False)
    convert(tmp_path,2,out,[0,1,0],True);p=load_packet(out)
    assert len(set(p.point_ids))==2
    assert p.rho_precision[p.is_query][0]==0
    assert np.isnan(p.confidence).all()
    assert np.allclose(p.seed_Twc[:,:3,:3],np.eye(3))
    assert np.all(p.available_after_s[~p.is_query]==1.)
    assert p.metadata['end_to_end_causal'] is False
