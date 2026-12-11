import numpy as np
import pytest
from scipy.optimize import minimize
from tools.joint_heading.track_error import profile_pixel_shift
from tools.joint_heading.solver import robust_block


def test_profile_equals_explicit_coloured_group_l1_and_radial_huber():
    e=np.array([[.2,-.4],[8.,-6.],[3.,5.]])
    W=np.tile([[.7,0.],[-.2,1.3]],(3,1,1));threshold=2.5
    result=profile_pixel_shift(e,W,threshold)
    for i in range(len(e)):
        def objective(delta):
            white=W[i]@(e[i]-delta)
            return .5*(white@white)+threshold*np.linalg.norm(W[i]@delta)
        fit=minimize(objective,result['delta_px'][i]+.3,method='Powell',options={'xtol':1e-10,'ftol':1e-10})
        assert fit.fun==pytest.approx(result['profiled_cost'][i],abs=2e-6)
        np.testing.assert_allclose(fit.x,result['delta_px'][i],atol=2e-5)
    white=np.einsum('nij,nj->ni',W,e);res=robust_block(white,threshold)
    np.testing.assert_allclose(.5*np.sum(res**2,axis=1),result['profiled_cost'],atol=1e-10)


def test_queries_are_not_tracking_correction_and_raw_errors_stay_immutable():
    e=np.array([[10.,0.],[10.,0.]]);before=e.copy()
    r=profile_pixel_shift(e,np.tile(np.eye(2),(2,1,1)),3.,is_query=np.array([True,False]))
    np.testing.assert_equal(r['delta_px'],[[0.,0.],[7.,0.]])
    np.testing.assert_equal(e,before)
    with pytest.raises(ValueError,match='Nonsingular'):profile_pixel_shift(e,np.zeros((2,2,2)),3.)
    with pytest.raises(ValueError,match='positive'):profile_pixel_shift(e,np.tile(np.eye(2),(2,1,1)),0.)


def test_joint_profile_is_confidence_free_even_for_zero_confidence():
    from tools.joint_heading.test_solver import synthetic
    from tools.joint_heading.config import Config
    from tools.joint_heading.packet import validate
    from tools.joint_heading.solver import solve
    packet=synthetic(frames=4,duration=.6);data={k:v.copy() for k,v in packet.data.items()};target=~data['is_query'];data['confidence'][target]=0.;packet=validate(data,dict(packet.metadata));before=packet.uv.copy()
    cfg=Config.from_dict({'confidence_power':0.,'depth_confidence_power':0.,'confidence_min':0.,'gyro_factor':'so3','bias_model':'constant','max_nfev':12})
    result=solve(packet,cfg,'bias',pixel_regularizer='track_l21')
    assert result['gyro_factors']==3 and result['gyro_residual_dimension']==9
    assert result['used_observations']==len(packet.uv)
    assert result['objective_after']<=result['objective_before']+1e-8
    np.testing.assert_equal(packet.uv,before)
    diagnostic=result['track_correction'];np.testing.assert_equal(diagnostic['raw_uv'],packet.uv[diagnostic['rows']])
    np.testing.assert_equal(diagnostic['delta_px'][packet.is_query[diagnostic['rows']]],0.)
    assert not diagnostic['tracker_mutated'] and not diagnostic['depth_resampled']
    with pytest.raises(ValueError,match='confidence'):solve(packet,Config(),'bias',pixel_regularizer='track_l21')


def test_component_control_uses_same_zero_confidence_measurements():
    from tools.joint_heading.test_solver import synthetic
    from tools.joint_heading.config import Config
    from tools.joint_heading.packet import validate
    from tools.joint_heading.solver import solve
    p=synthetic(frames=4,duration=.6);data={k:v.copy() for k,v in p.data.items()};data['confidence'][~data['is_query']]=0.;p=validate(data,dict(p.metadata));cfg=Config.from_dict({'confidence_power':0.,'depth_confidence_power':0.,'max_nfev':5})
    result=solve(p,cfg,'visual',confidence_free=True)
    assert result['used_observations']==len(p.uv) and result['confidence_free']
    assert result['track_correction'] is None
