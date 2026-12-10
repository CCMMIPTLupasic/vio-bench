import numpy as np
import pytest
from .geometry import whiten_observation, pixel_covariance, initialize_points, marginal_covariance


def test_conditional_whitening_is_full_correlated_gaussian():
    C=np.array([[2.,.3],[.3,1.]])
    g=np.array([.4,-.2]);ru=np.array([1.,-.7]);rd=.3;precision=9.
    S=np.zeros((3,3));S[:2,:2]=C;S[:2,2]=C@g;S[2,:2]=g@C;S[2,2]=1/precision+g@C@g
    result=whiten_observation(ru,rd,precision,C,g,False)
    assert result@result==pytest.approx(np.r_[ru,rd]@np.linalg.solve(S,np.r_[ru,rd]))


def test_missing_or_ambiguous_depth_keeps_pixel_factor():
    for precision,ambiguous in [(0,False),(8,True)]:
        r=whiten_observation(np.array([2.,3.]),np.nan,precision,np.eye(2),np.zeros(2),ambiguous)
        assert np.array_equal(r,[2.,3.])


def test_confidence_changes_variance_not_mean_and_is_configurable():
    assert np.allclose(pixel_covariance(None,.5,2.,2.,'required',False),np.eye(2)*16)
    assert np.allclose(pixel_covariance(None,np.nan,2.,1.,'nominal',False),np.eye(2)*4)
    assert np.allclose(pixel_covariance(None,np.nan,2.,1.,'required',True),np.eye(2)*4)
    with pytest.raises(ValueError,match='confidence'):pixel_covariance(None,np.nan,2.,1.,'required',False)
    with pytest.raises(ValueError):pixel_covariance(None,1.1,2.,1.,'required',False)


def test_covariance_rejects_non_spd_and_does_not_invent_weight_for_zero_confidence():
    with pytest.raises(ValueError):pixel_covariance(np.diag([1.,-1.]),.9,1.,1.,'required',False)
    assert pixel_covariance(None,0.,1.,1.,'required',False) is None


def test_supplied_pixel_covariance_is_authoritative_not_confidence_scaled_again():
    C=np.diag([4.,9.])
    np.testing.assert_array_equal(pixel_covariance(C,.5,2.,2.,'required',False),C)


def test_unknown_birth_depth_can_triangulate_without_creating_measurement():
    K=np.array([[100.,0,50.],[0,100.,50.],[0,0,1.]])
    T=np.tile(np.eye(4),(2,1,1));T[1,0,3]=1
    points=initialize_points(T,K,np.array([0,1]),np.array([7,7]),np.array([[50.,50.],[30.,50.]]),np.zeros(2),np.zeros(2),10.)
    assert np.allclose(points[7],[0,0,5],atol=1e-6)


def test_rank_deficiency_is_not_damped_into_confidence():
    cov,status=marginal_covariance(np.array([[1.,0.],[0.,0.]]),[0])
    assert cov is None and 'singular' in status
    cov,status=marginal_covariance(np.array([[2.,0.],[0.,4.]]),[0])
    assert np.allclose(cov,[[.25]])


def test_rank_check_is_invariant_to_parameter_units_without_damping():
    C,status=marginal_covariance(np.diag([1e-6,1e6]),[0,1])
    assert C is not None
    assert np.allclose(C,np.diag([1e12,1e-12]))
