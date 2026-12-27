import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gtsam as g
from scipy.spatial.transform import Rotation as R
from gyro_bias_graph import GyroStream,pose_gyro_factor,GyroVisualGraph


class ArrayData:
    """Only the tensor-to-CPU boundary; graph and optimizer are real GTSAM."""
    def __init__(self,a):self.a=np.asarray(a)
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.a


def fixture(root,*,mode='estimate',duration=5.,force=(0,0,9.81),changing=False,source_precision=40000.):
    t=np.arange(0,duration+1e-8,.2);ti=np.arange(-.01,duration+.021,.01)
    omega=np.array([.025,.01,.035]);bias=np.tile([.001,-.002,.0005],(len(ti),1))
    if changing:bias[:,1]+=.0015*np.clip((ti-1)/max(1,duration-1),0,1)
    imu=np.c_[ti*1e9,omega+bias] if force is None else np.c_[ti*1e9,omega+bias,np.tile(force,(len(ti),1))]
    np.savetxt(root/'imu.csv',imu,delimiter=',')
    cfg=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(root/'imu.csv'),T_imu_cam=np.eye(4).tolist(),gyro_bias_rad_s=[0,0,0],accel_bias_m_s2=[0,0,0],time_offset_s=0,max_gap_s=.03,gyro_density=.002,gyro_bias_sigma=.01,rotation_floor_rad=.001,noise=dict(accel_density=.05,gyro_density=.002,accel_bias_walk=.003,gyro_bias_walk=.0007),initial_specific_force=[0,0,9.81],lag_s=.8,gyro_mode=mode)
    (root/'cfg.json').write_text(json.dumps(cfg));graph=GyroVisualGraph(root/'cfg.json',t,root)
    points=np.array([[x,y,z] for x in [-1.4,0.,1.4] for y in [-.9,.9] for z in [6.,9.]])
    M=len(points);K=np.tile([180.,180.,100.,80.],(len(t),1));body=np.tile(np.eye(4),(len(t),1,1));body[:,:3,:3]=R.from_rotvec(t[:,None]*omega).as_matrix();body[:,:3,3]=np.c_[.18*t,.03*np.sin(t),.02*t]
    local=np.einsum('nji,nmj->nmi',body[:,:3,:3],points[None]-body[:,None,:3,3]);uv=local[:,:,:2]/local[:,:,2,None]*180+np.array([100,80]);rho=1/local[:,:,2];patch=np.c_[uv.reshape(-1,2),rho.ravel()]
    def ingest(n,seed_gauge=None):
        src=[];dst=[];pid=[];xy=[];measured=[]
        for i in range(max(0,n-4),n-1):
            for k in range(M):src.append(i);dst.append(n-1);pid.append(i*M+k);xy.append(uv[n-1,k]);measured.append(rho[n-1,k])
        measured=np.array(measured)
        depth=SimpleNamespace(sample=lambda dst,xy:(measured,np.full(len(measured),40000.),np.ones(len(measured),bool)))
        slam=SimpleNamespace(dprior_=ArrayData(rho.ravel()),dprior_w_=ArrayData(np.full(rho.size,source_precision)),tracked_depth=depth)
        seeds=body[:n].copy();seeds[:,:3,:3]=(R.from_matrix(seeds[:,:3,:3])*R.from_rotvec(t[:n,None]*np.array([.001,-.002,.0005]))).as_matrix()
        if seed_gauge is not None:seeds=seed_gauge@seeds
        graph.ingest(np.linalg.inv(seeds),patch,K,np.array(xy),np.ones((len(xy),2)),np.array(src),np.array(dst),np.array(pid),slam)
    return graph,t,body,bias[-1],ingest


class GyroGraphTests(unittest.TestCase):
    def test_rejected_depth_trials_stay_finite_with_correct_derivatives(self):
        from graph_vio import projected_residual,trial_exp
        for ell in [-800.,-50.01,-49.99,0.,49.99,50.01,800.]:
            value,derivative=trial_exp(ell);step=1e-4
            numeric=(trial_exp(ell+step)[0]-trial_exp(ell-step)[0])/(2*step)
            np.testing.assert_allclose(derivative,numeric,rtol=1e-6)
            T=np.eye(4);other=T.copy();other[0,3]=.1
            r,A,B,C=projected_residual(T,other,T,np.array([.1,.2,1.]),ell,[180,180,100,80],[118,116])
            self.assertTrue(all(np.isfinite(v).all() for v in [r,A,B,C]))
            numeric=(projected_residual(T,other,T,np.array([.1,.2,1.]),ell+step,[180,180,100,80],[118,116])[0]-projected_residual(T,other,T,np.array([.1,.2,1.]),ell-step,[180,180,100,80],[118,116])[0])/(2*step)
            np.testing.assert_allclose(C[:,0],numeric,rtol=1e-5,atol=1e-6)

    def test_existing_full_imu_backend_stays_stationary_through_marginalization(self):
        from graph_vio import GraphVIO
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,t,_,_,_=fixture(root,duration=2.)
            imu=np.loadtxt(root/'imu.csv',delimiter=',');imu[:,1:4]=0;imu[:,4:7]=[0,0,9.80665]
            np.savetxt(root/'imu.csv',imu,delimiter=',');backend=GraphVIO(root/'cfg.json',t,root)
            M=4;uv=np.array([[30.,30.],[70.,30.],[30.,70.],[70.,70.]])
            patch=np.tile(np.c_[uv,np.full(M,.25)],(len(t),1));K=np.tile([100.,100.,50.,50.],(len(t),1))
            for n in range(2,len(t)+1):
                src=np.repeat(np.arange(max(0,n-3),n-1),M);point=src*M+np.tile(np.arange(M),len(src)//M);dst=np.full(len(src),n-1);xy=np.tile(uv,(len(src)//M,1))
                depth=SimpleNamespace(sample=lambda dest,coords:(np.full(len(dest),.25),np.full(len(dest),40000.),np.ones(len(dest),bool)))
                slam=SimpleNamespace(dprior_=ArrayData(np.full(len(t)*M,.25)),dprior_w_=ArrayData(np.full(len(t)*M,40000.)),tracked_depth=depth)
                backend.ingest(np.tile(np.eye(4),(n,1,1)),patch,K,xy,np.ones(xy.shape),src,dst,point,slam)
            np.testing.assert_allclose(backend.estimate.atPose3(backend.key('x',len(t)-1)).matrix(),np.eye(4),atol=1e-8)
            self.assertTrue(backend.estimate.exists(backend.key('g',0)))
            self.assertTrue(backend.estimate.exists(backend.key('v',len(t)-1)))
            self.assertGreater(backend.summary['marginalized_keys'],0)

    def test_input_seed_gauge_change_does_not_move_accepted_graph(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            first,t,_,_,ingest=fixture(Path(a),duration=2.)
            second,_,_,_,ingest2=fixture(Path(b),duration=2.)
            gauge=np.eye(4);gauge[:3,:3]=R.from_rotvec([.7,-.3,.5]).as_matrix();gauge[:3,3]=[10.,-4.,3.]
            for n in range(2,len(t)+1):
                ingest(n);ingest2(n,seed_gauge=gauge if n>=7 else None)
                np.testing.assert_allclose(first.estimate.atPose3(first.key('x',n-1)).matrix(),second.estimate.atPose3(second.key('x',n-1)).matrix(),atol=1e-8)

    def test_native_pose_factor_jacobians_at_nonzero_rotation_and_bias(self):
        ti=np.arange(-.01,1.01,.01);w=np.c_[.2*np.sin(ti*4),.15*np.cos(ti*3),.08+ti*.02]
        stream=GyroStream(ti,w,density=.005,max_gap_s=.02);pam,last=stream.preintegrate(.1,.83,np.array([.003,-.002,.001]))
        f=pose_gyro_factor(0,1,pam,rotation_floor_rad=.003)
        v=g.Values();v.insert(g.symbol('x',0),g.Pose3(g.Rot3.Expmap([.3,-.2,.1]),np.array([1.,2.,3.])));v.insert(g.symbol('x',1),g.Pose3(g.Rot3.Expmap([-.2,.1,.4]),np.array([2.,-1.,3.])));v.insert(g.symbol('b',0),np.array([-.002,.001,.004]))
        linear=f.linearize(v);A,_=linear.jacobian();offset=0
        for key in linear.keys():
            dim=3 if key==g.symbol('b',0) else 6
            for k in range(dim):
                delta=np.eye(dim)[k]*1e-6;ys=[]
                for sign in [-1,1]:
                    trial=g.Values(v);trial.update(key,v.atVector(key)+sign*delta if dim==3 else v.atPose3(key).retract(sign*delta));ys.append(f.whitenedError(trial))
                np.testing.assert_allclose((ys[1]-ys[0])/2e-6,A[:,offset+k],rtol=1e-6,atol=2e-6)
            offset+=dim
        self.assertLessEqual(last,.83)

    def test_past_only_gyro_ignores_future_rates_and_rejects_dropout(self):
        t=np.arange(0,1.01,.01);w=np.tile([.1,.2,.3],(len(t),1));s=GyroStream(t,w,density=.005,max_gap_s=.02);a,_=s.preintegrate(.1,.405,np.zeros(3));w[t>.405]=1000
        b,_=GyroStream(t,w,density=.005,max_gap_s=.02).preintegrate(.1,.405,np.zeros(3));np.testing.assert_allclose(a.deltaRij().matrix(),b.deltaRij().matrix(),atol=0)
        with self.assertRaisesRegex(ValueError,'dropout'):s.preintegrate(.9,1.1,np.zeros(3))

    def test_shared_raw_graph_recovers_bias_and_marginalizes_old_states(self):
        with tempfile.TemporaryDirectory() as d:
            graph,t,truth,bias,ingest=fixture(Path(d))
            for n in range(2,len(t)+1):ingest(n)
            estimate=graph.estimate.atPose3(graph.key('x',len(t)-1));error=np.degrees((R.from_matrix(estimate.rotation().matrix()).inv()*R.from_matrix(truth[-1,:3,:3])).magnitude())
            np.testing.assert_allclose(graph.estimate.atVector(graph.key('b',len(t)-1)),bias,atol=.0007)
            self.assertLess(error,.1);self.assertLess(np.linalg.norm(estimate.translation()-truth[-1,:3,3]),.03)
            self.assertFalse(graph.estimate.exists(graph.key('b',0)));self.assertGreater(graph.summary['marginalized_keys'],0)
            self.assertTrue(graph.summary['complete_objective_checked']);self.assertGreater(graph.summary['complete_objective']['after']['marginal_factors'],0)
            self.assertFalse(graph.summary['accelerometer_used']);self.assertFalse(any(g.Symbol(k).chr() in [ord('g'),ord('v')] for k in graph.estimate.keys()))

    def test_changing_bias_prefix_and_accelerometer_independence(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            first,t,truth,bias,ingest=fixture(Path(a),duration=3.,changing=True)
            prefix=None
            published=None
            for n in range(2,len(t)+1):
                ingest(n)
                first.emit_current(float(t[n-1]),output_frame='imu')
                if n==9:
                    prefix=first.estimate.atPose3(first.key('x',n-1)).matrix()
                    published=first.emitted_path.read_bytes()
            second,_,_,_,ingest2=fixture(Path(b),duration=3.,force=None,changing=True)
            for n in range(2,10):ingest2(n)
            np.testing.assert_allclose(prefix,second.estimate.atPose3(second.key('x',8)).matrix(),atol=1e-10)
            for n in range(10,len(t)+1):ingest2(n)
            np.testing.assert_allclose(first.estimate.atPose3(first.key('x',len(t)-1)).matrix(),second.estimate.atPose3(second.key('x',len(t)-1)).matrix(),atol=1e-10)
            np.testing.assert_allclose(first.estimate.atVector(first.key('b',len(t)-1)),bias,atol=.001)
            self.assertTrue(first.emitted_path.read_bytes().startswith(published))
            self.assertFalse(first.summary['hard_heading_replacement'])
            first.emitted.close()

if __name__=='__main__':unittest.main()
