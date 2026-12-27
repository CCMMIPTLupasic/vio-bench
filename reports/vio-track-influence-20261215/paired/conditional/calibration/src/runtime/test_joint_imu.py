"""CPU scientific/integration checks. Synthetic noise is NOT sensor calibration."""
import copy
import unittest
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from imu_factor_reference import BodyState, residual
from imu_preintegration import IMUNoise, IMUStream, exp, hat, factor_linearization
from joint_imu import JointIMU, GaussianPrior, marginalize, torch_joint_step, camera_matrices_from_pose_data, constrained_gravity_step


G=np.array([0.,0.,-9.80665])
NOISE=IMUNoise(.02,.002,.001,.0001)


def config():
    return dict(gravity_world=G.tolist(),gravity_magnitude=np.linalg.norm(G),gravity_norm_sigma=.005,
        initial_velocity_world=[0.,0.,0.],initial_accel_bias=[0.,0.,0.],initial_gyro_bias=[0.,0.,0.],
        initial_velocity_sigma=.01,initial_accel_bias_sigma=.001,initial_gyro_bias_sigma=.001,
        initial_gravity_sigma=.01,calibration_source='synthetic analytic test, NOT real calibration',
        initialization_source='synthetic known initial state',noise=NOISE.__dict__,max_gap_s=.011,imu_to_camera_offset_s=0.)


def stream(w=None,f=None,stop=2.):
    t=np.linspace(0,stop,round(stop/.01)+1)
    if w is None:w=np.tile([.1,-.07,.2],(len(t),1))
    if f is None:f=np.column_stack((.3*np.sin(t),.2*np.cos(t),np.full(len(t),9.80665)))
    return IMUStream(t,w,f,NOISE,.011)


def perturb(s,k,delta):
    R=s.R.copy();p=s.p.copy();v=s.v.copy();b=s.bias.copy()
    if k<3:R=R@exp(np.eye(3)[k]*delta)
    elif k<6:p=p+R@np.eye(3)[k-3]*delta
    elif k<9:v[k-6]+=delta
    else:b[k-9]+=delta
    return BodyState(R,p,v,b)


def camera_step(T,dx):
    Xi=np.zeros((4,4));Xi[:3,:3]=hat(dx[3:]);Xi[:3,3]=dx[:3]
    return expm(Xi)@T


class PreintegrationTests(unittest.TestCase):
    def test_batched_preintegrals_match_scalar_with_irregular_boundaries_and_bias(self):
        s=stream();starts=np.array([.003,.277,.53,.82]);ends=np.array([.203,.437,.811,1.237])
        biases=np.random.default_rng(9).normal(size=(4,6))*.01
        batch=s.integrate_many(starts,ends,biases)
        for a,b,bias,m in zip(starts,ends,biases,batch):
            scalar=s.integrate(a,b,bias)
            for name in ('delta_R','delta_p','delta_v','bias_jacobian','covariance'):
                np.testing.assert_allclose(getattr(m,name),getattr(scalar,name),rtol=1e-11,atol=2e-13)

    def test_stationary_and_constant_measurement_exact(self):
        s=stream(w=np.zeros((201,3)),f=np.tile(-G,(201,1)))
        m=s.integrate(.003,1.237,np.zeros(6));dt=m.dt
        np.testing.assert_allclose(m.delta_R,np.eye(3),atol=1e-12)
        np.testing.assert_allclose(m.delta_v,-G*dt,atol=1e-12)
        np.testing.assert_allclose(m.delta_p,-.5*G*dt**2,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(m.covariance).min(),0)
        state=BodyState(np.eye(3),np.zeros(3),np.zeros(3),np.zeros(6))
        np.testing.assert_allclose(residual(state,state,G,m),0,atol=1e-8)

    def test_all_bias_jacobians_match_reintegration(self):
        s=stream();bias=np.array([.05,-.03,.02,.002,-.001,.003]);m=s.integrate(.013,1.177,bias)
        numerical=[];eps=1e-6
        for k in range(6):
            b=bias.copy();b[k]+=eps;hi=s.integrate(.013,1.177,b)
            b[k]-=2*eps;lo=s.integrate(.013,1.177,b)
            dtheta=(Rotation.from_matrix(m.delta_R.T@hi.delta_R).as_rotvec()-
                    Rotation.from_matrix(m.delta_R.T@lo.delta_R).as_rotvec())/(2*eps)
            numerical.append(np.r_[dtheta,(hi.delta_p-lo.delta_p)/(2*eps),(hi.delta_v-lo.delta_v)/(2*eps)])
        np.testing.assert_allclose(m.bias_jacobian,np.array(numerical).T,atol=2e-8,rtol=1e-6)

    def test_factor_all_state_and_gravity_jacobians(self):
        s=stream();m=s.integrate(.017,.437,np.zeros(6))
        a=BodyState(exp(np.array([.2,-.15,.1])),np.array([1.,-2.,.5]),np.array([.3,.2,-.1]),np.array([.02,-.01,.01,.001,-.002,.003]))
        b=BodyState(exp(np.array([.25,-.17,.3])),np.array([1.2,-1.8,.6]),np.array([.4,.1,-.2]),a.bias+.0001)
        r,Ji,Jj,Jg=factor_linearization(a,b,G,m);eps=2e-7
        for which,J in ((0,Ji),(1,Jj),(2,Jg)):
            numeric=[]
            for k in range(J.shape[1]):
                values=[]
                for sign in (-1,1):
                    aa=perturb(a,k,sign*eps) if which==0 else a
                    bb=perturb(b,k,sign*eps) if which==1 else b
                    gg=G+np.eye(3)[k]*sign*eps if which==2 else G
                    values.append(residual(aa,bb,gg,m))
                numeric.append((values[1]-values[0])/(2*eps))
            np.testing.assert_allclose(J,np.array(numeric).T,atol=2e-4,rtol=2e-5)

    def test_covariance_white_accel_integral_and_density_scaling(self):
        t=np.array([0.,.007]);z=np.zeros((2,3));s=IMUStream(t,z,z,NOISE,.01)
        m=s.integrate(0.,.007,np.zeros(6));dt=.007
        np.testing.assert_allclose(m.covariance[3:6,3:6],np.eye(3)*NOISE.accel_density**2*dt**3/3,atol=1e-20)
        np.testing.assert_allclose(m.covariance[3:6,6:9],np.eye(3)*NOISE.accel_density**2*dt**2/2,atol=1e-20)
        louder=IMUNoise(*[2*x for x in NOISE.__dict__.values()])
        twice=IMUStream(t,z,z,louder,.01).integrate(0.,.007,np.zeros(6))
        np.testing.assert_allclose(twice.covariance,4*m.covariance,atol=1e-20)

    def test_refuses_gaps_extrapolation_and_duplicate_time(self):
        s=stream()
        for lo,hi in ((-.001,.1),(1.9,2.001),(.5,.4)):
            with self.assertRaises(ValueError):s.integrate(lo,hi,np.zeros(6))
        with self.assertRaises(ValueError):IMUStream([0,0],np.zeros((2,3)),np.zeros((2,3)),NOISE,.01)
        bad=IMUStream([0,.1],np.zeros((2,3)),np.zeros((2,3)),NOISE,.02)
        with self.assertRaises(ValueError):bad.integrate(.03,.04,np.zeros(6))

    def test_stride_does_not_drop_raw_samples(self):
        s=stream();m=s.integrate(.003,1.137,np.zeros(6))
        # Exact composition at an existing raw-IMU knot. Splitting *inside* a
        # sample changes the Euler discretization, so it is not exact there.
        left=s.integrate(.003,.5,np.zeros(6));right=s.integrate(.5,1.137,np.zeros(6))
        self.assertEqual(len(s.segments(.003,1.137)[0]),114)
        np.testing.assert_allclose(m.delta_R,left.delta_R@right.delta_R,atol=2e-12)
        np.testing.assert_allclose(m.delta_v,left.delta_v+left.delta_R@right.delta_v,atol=2e-12)
        np.testing.assert_allclose(m.delta_p,left.delta_p+left.delta_v*right.dt+left.delta_R@right.delta_p,atol=2e-12)


class JointBackendTests(unittest.TestCase):
    def test_auxiliary_LM_can_invent_speed_but_profile_does_not(self):
        s=stream(w=np.zeros((201,3)),f=np.tile(-G,(201,1)))
        times=np.array([0.,.2,.4,.6]);T=np.tile(np.eye(4),(4,1,1));T[:,0,3]=-times
        cfg=config();cfg['initial_velocity_sigma']=1e6
        legacy=JointIMU(s,np.eye(4),cfg).solve(T,times,1,np.eye(18),np.zeros(18),ep=1e-6)
        cfg['auxiliary_policy']='profile'
        corrected=JointIMU(s,np.eye(4),cfg).solve(T,times,1,np.eye(18),np.zeros(18),ep=1e-6)
        self.assertGreater(np.max(np.abs(legacy)),.01)
        np.testing.assert_allclose(corrected,0,atol=1e-9)

    def test_profile_matches_independent_joint_dense_with_pose_only_damping(self):
        cfg=config();cfg['auxiliary_policy']='profile'
        times=np.array([.1,.3,.5]);T=np.tile(np.eye(4),(3,1,1));T[:,0,3]=[0.,-.01,-.025]
        e=JointIMU(stream(),np.eye(4),cfg);H,y,info=e.normal_equations(T,times,1);n=info['pose_dim']
        S=np.eye(n)*150.;v=np.linspace(-.05,.05,n);H[:n,:n]+=S;y[:n]+=v
        profile=H[:n,:n]-H[:n,n:]@np.linalg.solve(H[n:,n:],H[n:,:n])
        H[np.arange(n),np.arange(n)]+=10.+1e-4*np.maximum(np.diag(profile),0.)+1e-9
        expected=np.linalg.solve(H,y)
        dx=e.solve(T,times,1,S,v,ep=10.)
        np.testing.assert_allclose(dx.ravel(),expected[:n],atol=1e-10)

    def test_window_local_matches_fresh_truncated_batch_with_same_active_state(self):
        s=stream();times=np.linspace(.1,1.3,7);T=np.tile(np.eye(4),(7,1,1))
        T[:,0,3]=-.3*times
        cfg=config();cfg['boundary_policy']='window_local'
        engine=JointIMU(s,np.eye(4),cfg);engine.ensure_states(T,times)
        H,y,info=engine.normal_equations(T,times,4)
        fresh=JointIMU(s,np.eye(4),cfg);fresh.aux=[x.copy() for x in engine.aux[3:]]
        Hb,yb,_=fresh.normal_equations(T[3:],times[3:],1)
        np.testing.assert_array_equal(H,Hb);np.testing.assert_array_equal(y,yb)
        self.assertEqual(info['active_edges'],3);self.assertEqual(engine.marginalized_edges,0)
        # No posterior-to-prior feedback or repeated information at fixed state.
        Hp=engine.prior.H.copy();origin=engine.prior.origin.copy()
        H2,y2,_=engine.normal_equations(T,times,4)
        np.testing.assert_array_equal(H,H2);np.testing.assert_array_equal(y,y2)
        np.testing.assert_array_equal(Hp,engine.prior.H);np.testing.assert_array_equal(origin,engine.prior.origin)
        self.assertAlmostEqual(engine.prior.H[0,0],1e-12)

    def test_window_local_does_not_read_expired_pose_history(self):
        cfg=config();cfg['boundary_policy']='window_local'
        times=np.linspace(.1,1.3,7);T=np.tile(np.eye(4),(7,1,1));engine=JointIMU(stream(),np.eye(4),cfg)
        H,y,_=engine.normal_equations(T,times,4)
        changed=T.copy();changed[:3,:3,3]=12345.
        Hb,yb,_=engine.normal_equations(changed,times,4)
        np.testing.assert_array_equal(H,Hb);np.testing.assert_array_equal(y,yb)

    def test_window_local_constant_velocity_does_not_invent_speed_measurement(self):
        s=stream(w=np.zeros((201,3)),f=np.tile(-G,(201,1)))
        times=np.array([0.,.2,.4,.6]);T=np.tile(np.eye(4),(4,1,1));cfg=config()
        cfg['boundary_policy']='window_local';cfg['initial_velocity_world']=[0.,0.,0.]
        for speed in (1.,.85):
            T[:,0,3]=-times*speed;engine=JointIMU(s,np.eye(4),cfg)
            dx=engine.solve(T,times,1,np.eye(18),np.zeros(18),ep=1e-6)
            np.testing.assert_allclose(dx,0,atol=1e-9)

    def test_gravity_tangent_step_matches_independent_KKT(self):
        rng=np.random.default_rng(22);A=rng.normal(size=(21,21));H=A.T@A+np.eye(21);y=rng.normal(size=21)
        a=np.r_[np.zeros(18),G/np.linalg.norm(G)]
        K=np.block([[H,a[:,None]],[a[None],np.zeros((1,1))]])
        expected=np.linalg.solve(K,np.r_[y,0.])[:21]
        actual=constrained_gravity_step(H,y,G,np.linalg.norm(G))
        np.testing.assert_allclose(actual,expected,atol=1e-12);self.assertLess(abs(a@actual),1e-12)

    def test_batched_normal_system_equivalence_and_exact_gravity_norm(self):
        s=stream();times=np.array([.1,.3,.5,.7]);T=np.tile(np.eye(4),(4,1,1));cfg=config()
        scalar=JointIMU(s,np.eye(4),cfg);cfg_batch=copy.deepcopy(cfg);cfg_batch['preintegration_backend']='batched'
        batch=JointIMU(s,np.eye(4),cfg_batch)
        H,y,_=scalar.normal_equations(T,times,1);Hb,yb,_=batch.normal_equations(T,times,1)
        np.testing.assert_allclose(Hb,H,rtol=2e-10,atol=2e-5);np.testing.assert_allclose(yb,y,rtol=2e-10,atol=1e-7)
        cfg_batch['gravity_constraint']='sphere';sphere=JointIMU(s,np.eye(4),cfg_batch)
        for _ in range(4):
            sphere.solve(T,times,1,np.eye(18)*100,np.ones(18)*.1)
            self.assertAlmostEqual(np.linalg.norm(sphere.gravity),np.linalg.norm(G),places=12)

    def test_imu_delay_uses_physical_timestamps(self):
        from types import SimpleNamespace
        # This pure timestamp gate does not need cv2 or either OpenMP runtime.
        import ast
        from pathlib import Path
        path=Path(__file__).with_name('leap_stereo.py');tree=ast.parse(path.read_text())
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='joint_imu_active']
        ns={};exec(compile(tree,str(path),'exec'),ns);joint_imu_active=ns['joint_imu_active']
        slam=SimpleNamespace(joint_imu=object(),imu_start_seconds=20.,tlist=[100.,100.2,119.99,120.01])
        self.assertFalse(joint_imu_active(slam,3));self.assertTrue(joint_imu_active(slam,4))
        self.assertFalse(joint_imu_active(SimpleNamespace(joint_imu=None),1))

    def test_active_only_pose_conversion_preserves_full_normal_system(self):
        class FullHistory(JointIMU):
            def states(self,T_cw,start=0):return super().states(T_cw,start=0)
        s=stream();times=np.linspace(.1,1.3,7);T=np.tile(np.eye(4),(7,1,1))
        for i,t in enumerate(times):T[i,:3,:3]=exp(np.array([.01*t,-.02*t,.03*t]));T[i,:3,3]=[.1*t,.02*t*t,0.]
        full=FullHistory(s,np.eye(4),config());active=JointIMU(s,np.eye(4),config())
        for _ in range(2):
            H,y,_=full.normal_equations(T,times,4);Ha,ya,_=active.normal_equations(T,times,4)
            np.testing.assert_array_equal(H,Ha);np.testing.assert_array_equal(y,ya)

    def test_marginal_prior_matches_full_gaussian_and_shift(self):
        rng=np.random.default_rng(31);A=rng.normal(size=(21,21));H=A.T@A+np.eye(21)
        y=rng.normal(size=21);x=rng.normal(size=21);keep=np.arange(9,21)
        p=marginalize(H,y,keep,x);full=np.linalg.solve(H,y)
        np.testing.assert_allclose(np.linalg.solve(p.H,p.rhs),full[keep],atol=1e-12)
        shift=rng.normal(size=12)*.1;Hp,yp=p.at(p.origin+shift)
        np.testing.assert_allclose(np.linalg.solve(Hp,yp)+shift,full[keep],atol=1e-12)

    def test_conditional_sliding_prior_equals_all_expired_factors(self):
        s=stream(w=np.zeros((201,3)),f=np.tile(-G,(201,1)))
        times=np.array([0.,.2,.4,.6]);T=np.tile(np.eye(4),(4,1,1));cfg=config()
        full=JointIMU(s,np.eye(4),cfg);H,y,_=full.normal_equations(T,times,1)
        # Fix ALL pose increments, then eliminate aux0,aux1 from the batch IMU model.
        auxH=H[18:,18:];auxy=y[18:];keep=np.arange(18,len(auxy))
        expected=marginalize(auxH,auxy,keep,np.zeros(len(auxy)))
        slid=JointIMU(s,np.eye(4),cfg);Hs,ys,info=slid.normal_equations(T,times,3)
        np.testing.assert_allclose(Hs[6:,6:],expected.H,atol=.1,rtol=1e-7)
        np.testing.assert_allclose(ys[6:],expected.rhs,atol=1e-6)
        self.assertEqual(info['active_edges'],1);self.assertEqual(slid.marginalized_edges,2)
        before=slid.prior.H.copy();slid.normal_equations(T,times,3)
        np.testing.assert_array_equal(before,slid.prior.H)

    def test_joint_pose_jacobian_with_rotated_camera_and_metric_arm(self):
        s=stream();times=np.array([.1,.4]);cfg=config()
        Tcb=np.eye(4);Tcb[:3,:3]=exp(np.array([.1,-.2,.05]));Tcb[:3,3]=[.2,-.1,.05]
        T=np.tile(np.eye(4),(2,1,1));T[1,:3,:3]=exp(np.array([-.1,.05,.2]));T[1,:3,3]=[.03,-.04,.01]
        engine=JointIMU(s,Tcb,cfg);engine.ensure_states(T,times);states=engine.states(T)
        m=s.integrate(*times,states[0].bias);_,_,Jj,_=factor_linearization(*states,engine.gravity,m)
        numeric=[];eps=1e-7
        for k in range(6):
            rows=[]
            for sign in (-1,1):
                changed=T.copy();d=np.eye(6)[k]*sign*eps;changed[1]=camera_step(T[1],d)
                st=engine.states(changed);rows.append(residual(*st,engine.gravity,m))
            numeric.append((rows[1]-rows[0])/(2*eps))
        np.testing.assert_allclose(Jj[:,:6]@engine.bridge,np.array(numeric).T,rtol=2e-5,atol=1e-4)

    def test_accelerating_joint_solve_corrects_visual_metric_scale(self):
        s=stream(w=np.zeros((201,3)));times=np.linspace(0,2,11)
        truth=np.tile(np.eye(4),(len(times),1,1));v=np.zeros(3);p=np.zeros(3)
        for i in range(1,len(times)):
            m=s.integrate(times[i-1],times[i],np.zeros(6));p+=v*m.dt+.5*G*m.dt**2+m.delta_p;v+=G*m.dt+m.delta_v
            truth[i,:3,3]=-p
        target=truth.copy();target[:,:3,3]*=.85;T=target.copy();engine=JointIMU(s,np.eye(4),config())
        n=len(times)-1;S=np.diag(np.tile([1.,1.,1.,1e8,1e8,1e8],n))
        for _ in range(7):
            visual_rhs=np.zeros((n,6));visual_rhs[:,:3]=target[1:,:3,3]-T[1:,:3,3]
            # High rotational weight anchors R=I, translation Jacobian is identity at I.
            visual_rhs[:,3:]=-Rotation.from_matrix(T[1:,:3,:3]).as_rotvec()*1e8
            dx=engine.solve(T,times,1,S,visual_rhs.reshape(-1),ep=1e-6,lm=1e-8)
            for i in range(n):T[i+1]=camera_step(T[i+1],dx[i])
        baseline=np.linalg.norm(target[-1,:3,3]-truth[-1,:3,3]);error=np.linalg.norm(T[-1,:3,3]-truth[-1,:3,3])
        self.assertLess(error,baseline*.1)

    def test_torch_adapter_layout_matches_dense_solver(self):
        import torch
        times=[0.,.2,.4];T=np.tile(np.eye(4),(3,1,1));s=stream()
        rng=np.random.default_rng(3);A=rng.normal(size=(12,12));S=A.T@A+np.eye(12);y=rng.normal(size=12)*.01
        direct=JointIMU(s,np.eye(4),config()).solve(T,times,1,S,y)
        engine=JointIMU(s,np.eye(4),config())
        class Poses:
            data=torch.tensor(np.c_[T[:,:3,3],Rotation.from_matrix(T[:,:3,:3]).as_quat()][None])
            def matrix(self):return torch.tensor(T[None],dtype=torch.float64)
        blocks=torch.tensor(S.reshape(2,6,2,6).transpose(0,2,1,3)[None])
        rhs=torch.tensor(y.reshape(1,2,1,6,1))
        result=torch_joint_step(engine,Poses(),times,1,blocks,rhs,10.)
        np.testing.assert_allclose(result.numpy().reshape(2,6),direct,atol=1e-10)

    def test_fp32_pose_bridge_normalizes_quaternion_without_relaxing_SO3(self):
        q=Rotation.from_euler('xyz',[.3,-.7,1.2]).as_quat().astype(np.float32)
        data=np.r_[[1.,-2.,3.],q*(1+2e-6)][None].astype(np.float32)
        T,error=camera_matrices_from_pose_data(data)
        self.assertGreater(error,1e-6)
        np.testing.assert_allclose(T[0,:3,:3].T@T[0,:3,:3],np.eye(3),atol=1e-14)
        np.testing.assert_allclose(T[0,:3,:3],Rotation.from_quat(q).as_matrix(),atol=1e-7)
        data[:,3:]*=1.001
        with self.assertRaisesRegex(ValueError,'norm drift'):camera_matrices_from_pose_data(data)

    def test_constant_speed_scale_is_not_observable_from_imu(self):
        s=stream(w=np.zeros((201,3)),f=np.tile(-G,(201,1)))
        times=np.array([0.,.2,.4,.6]);T=np.tile(np.eye(4),(4,1,1))
        # Both 1 m/s and .85 m/s are equally valid IMU solutions. A broad
        # initial-velocity prior must not supply an invented scale observation.
        for speed in (1.,.85):
            T[:,0,3]=-times*speed;cfg=config();cfg['initial_velocity_world']=[speed,0,0]
            cfg['initial_velocity_sigma']=1e5;engine=JointIMU(s,np.eye(4),cfg)
            dx=engine.solve(T,times,1,np.eye(18),np.zeros(18),ep=1e-6)
            np.testing.assert_allclose(dx,0,atol=1e-8)

    def test_configuration_requires_provenance_and_valid_rigid_extrinsic(self):
        cfg=config();imu=np.column_stack((np.arange(10)*1e7,np.zeros((10,6))))
        cfg.pop('calibration_source')
        with self.assertRaises(ValueError):JointIMU.from_config(imu,np.eye(4),cfg)
        bad=np.eye(4);bad[0,0]=2
        with self.assertRaises(ValueError):JointIMU(stream(),bad,config())

    def test_time_offset_maps_imu_clock_to_camera_clock(self):
        raw=stream();shifted=IMUStream(raw.t-.15,raw.gyro,raw.accel,NOISE,.011,time_offset_s=.15)
        a=raw.integrate(.2,.8,np.zeros(6));b=shifted.integrate(.2,.8,np.zeros(6))
        np.testing.assert_allclose(a.delta_p,b.delta_p,atol=1e-12)
        np.testing.assert_allclose(a.covariance,b.covariance,atol=1e-12)


if __name__=='__main__':unittest.main()
