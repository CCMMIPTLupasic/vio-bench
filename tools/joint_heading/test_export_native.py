import json
import numpy as np
import pytest
from .export_native import collect_observations, seed_span, validate_calibration, trim_unobserved_ends


def capture(root,confidence=True):
    (root/'track_cache').mkdir();(root/'query_points').mkdir()
    q=np.array([[[0.,1.,1.],[0.,2.,1.]]]);xy=np.array([[[[1.,1.],[2.,1.]],[[1.5,1.],[2.5,1.]]]])
    a=dict(queries=q,tracks=xy,visibility=np.ones((1,2,2),bool))
    if confidence:a['confidence']=np.full((1,2,2),.8)
    np.savez(root/'track_cache/frame_000002.npz',**a)
    np.savez(root/'query_points/frame_000000.npz',xy=q[0,:,1:],valid=np.array([True,True]))


def test_native_export_keeps_no_birth_depth_scores_ids_and_prediction_availability(tmp_path):
    capture(tmp_path)
    def depth(frame,xy):return (0.,0.) if frame==0 else (.2,100.)
    a,stats=collect_observations(tmp_path,np.array([0.,1.]),0,2,2,depth,False)
    assert set(a['point_ids'])=={0,1}
    assert np.all(a['rho_precision'][a['is_query']]==0)
    assert np.all(a['confidence'][~a['is_query']]==.8)
    assert np.all(a['available_after_s'][~a['is_query']]==1.)
    assert len(a['uv'])==4


def test_missing_confidence_fails_unless_explicit_nominal(tmp_path):
    capture(tmp_path,False)
    with pytest.raises(ValueError,match='confidence'):collect_observations(tmp_path,[0.,1.],0,2,2,lambda f,xy:(0,0),False)
    a,_=collect_observations(tmp_path,[0.,1.],0,2,2,lambda f,xy:(0,0),True)
    assert np.isnan(a['confidence']).all()


def test_pose_seed_mapping_never_interpolates_missing_camera_frames():
    times=np.array([0.,1.,2.,3.,4.]);traj=np.array([[1.,0,0,0,0,0,0,1],[2.,0,0,0,0,0,0,1],[4.,0,0,0,0,0,0,1]])
    first,end,poses=seed_span(times,traj,8,np.eye(4),'camera')
    assert (first,end)==(1,3) and len(poses)==2
    with pytest.raises(ValueError):seed_span(times,traj,8,np.eye(4),'guess')


def test_capture_frame_and_intrinsics_extrinsics_must_match_declared_sensor():
    validate_calibration({'output_frame':'imu'},'body',np.eye(4),{'T_imu_rect':np.eye(4).tolist()})
    with pytest.raises(ValueError,match='frame'):
        validate_calibration({'output_frame':'camera'},'body',np.eye(4),{})
    wrong=np.eye(4);wrong[0,3]=.1
    with pytest.raises(ValueError,match='extrinsics'):
        validate_calibration({'output_frame':'camera'},'camera',np.eye(4),{'T_imu_rect':wrong.tolist()})


def test_unobserved_seed_ends_are_trimmed_without_reanchoring_points():
    obs=dict(obs_frame=np.array([1,2]),point_ids=np.array([100,100]),is_query=np.array([True,False]))
    poses=np.tile(np.eye(4),(4,1,1));poses[:,0,3]=np.arange(4)
    result,first,end,T=trim_unobserved_ends(obs,10,14,poses)
    assert (first,end)==(11,13)
    assert result['obs_frame'].tolist()==[0,1] and result['point_ids'].tolist()==[100,100]
    assert result['is_query'].tolist()==[True,False]
    assert T[:,0,3].tolist()==[1,2]


def test_actual_native_export_cli_with_numeric_imu_and_provider_boundary(tmp_path):
    import subprocess,sys
    from pathlib import Path
    from .packet import load_packet
    runtime=tmp_path/'runtime';runtime.mkdir()
    # API double isolates provider I/O; no torch/model/runtime inference.
    (runtime/'rgbd_inputs.py').write_text('''import numpy as np
def selected_rows(rows,stride,t_max,max_frames): return rows[::stride][:max_frames]
class RGBDSequence:
    def __init__(self,asl,**kwargs):
        self.rows=[(0,'0.png'),(1000000000,'1.png')]
        self.intrinsics={'fx':100.,'fy':100.,'cx':1.,'cy':1.,'T_imu_rect':np.eye(4).tolist()}
    def load(self,*row): return np.ones((4,4))*.2,np.ones((4,4))*100.
''')
    cap=tmp_path/'cap';cap.mkdir();capture(cap)
    (cap/'run_stats.json').write_text('{"output_frame":"camera"}')
    (cap/'track_cache/manifest.json').write_text(json.dumps(dict(rgbd={},data={},stride=1,t_max=2.,max_frames=2,patches=2)))
    np.savetxt(cap/'traj_tum.txt',[[0,0,0,0,0,0,0,1],[1,.1,0,0,0,0,0,1]])
    imu=tmp_path/'imu.csv';np.savetxt(imu,np.column_stack([np.arange(0,1.01,.01)*1e9,np.zeros((101,3))]),delimiter=',')
    cal=tmp_path/'cal.json';cal.write_text(json.dumps({'T_imu_cam':np.eye(4).tolist()}))
    repo=Path(__file__).resolve().parents[2];out=tmp_path/'new.npz'
    child=subprocess.run([sys.executable,'-m','tools.joint_heading.export_native','--runtime-source',str(runtime),'--asl',str(tmp_path),'--capture',str(cap),'--imu-config',str(cal),'--imu-csv',str(imu),'--imu-timestamp-unit','ns','--trajectory-frame','camera','--up-world','0','0','1','--out',str(out)],cwd=repo,capture_output=True,text=True)
    assert child.returncode==0,child.stderr
    packet=load_packet(out)
    assert len(packet.timestamps_s)==2 and len(packet.uv)==4
    np.testing.assert_allclose(packet.gyro_timestamps_s[-1],1.)


def test_seed_span_can_export_a_fixed_later_window_without_interpolation():
    t=np.arange(6,dtype=float);traj=np.column_stack([t,np.zeros((6,6)),np.ones(6)])
    first,end,T=seed_span(t,traj,3,np.eye(4),'camera',start_frame=2)
    assert (first,end,len(T))==(2,5,3)


def test_latest_revision_is_bounded_by_window_end(tmp_path):
    capture(tmp_path)
    q=np.array([[[0.,1.,1.],[0.,2.,1.]]]);xy=np.array([[[[1.,1.],[2.,1.]],[[5.,1.],[6.,1.]],[[7.,1.],[8.,1.]]]])
    np.savez(tmp_path/'track_cache/frame_000003.npz',queries=q,tracks=xy,visibility=np.ones((1,3,2),bool),confidence=np.full((1,3,2),.7))
    args=(tmp_path,np.arange(3,dtype=float),0,3,2,lambda f,xy:(.2,100.),False)
    earliest,_=collect_observations(*args)
    latest,_=collect_observations(*args,latest_at_window_end=True)
    np.testing.assert_allclose(earliest['uv'][earliest['obs_frame']==1,0],[1.5,2.5])
    np.testing.assert_allclose(latest['uv'][latest['obs_frame']==1,0],[5.,6.])
    bounded,_=collect_observations(tmp_path,np.arange(3,dtype=float),0,2,2,lambda f,xy:(.2,100.),False,latest_at_window_end=True)
    np.testing.assert_allclose(bounded['uv'][bounded['obs_frame']==1,0],[1.5,2.5])
