import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.track_geometry.multiview import predict_point
from tools.track_geometry.gyro_epipolar import fit_epipolar,score_epipolar


def scene():
    t=np.arange(5)*.2;T=np.tile(np.eye(4),(5,1,1));T[:,0,3]=t
    K=np.array([[200.,0,160],[0,200.,120],[0,0,1.]]);P=np.array([.3,.1,5.])
    uv=[]
    for pose in T:
        z=pose[:3,:3].T@(P-pose[:3,3]);q=K@z;uv.append(q[:2]/q[2])
    return T,K,np.array(uv)


def test_multiview_predicts_omitted_target_and_covariance_grows_with_pose_error():
    T,K,uv=scene();frames=np.arange(4);C=np.tile(np.eye(2)*.25,(4,1,1));Cp=np.eye(24)*1e-10
    r=predict_point(T,K,frames,uv[:4],C,4,Cp)
    assert r['available'];np.testing.assert_allclose(r['mean'],uv[4],atol=1e-7)
    broad=predict_point(T,K,frames,uv[:4],C,4,Cp*1e6)
    assert np.trace(broad['covariance'])>2*np.trace(r['covariance'])


def test_multiview_no_parallax_or_future_history_is_not_a_precise_prediction():
    T,K,uv=scene();T[:,:3,3]=0;C=np.tile(np.eye(2),(4,1,1))
    r=predict_point(T,K,np.arange(4),uv[:4],C,4,np.eye(24)*1e-5)
    assert not r['available']
    with pytest.raises(ValueError,match='past'):
        predict_point(T,K,np.array([0,1,2,4]),uv[:4],C,4,np.eye(24)*1e-5)


def test_point_predictive_covariance_matches_monte_carlo_with_correlated_poses():
    T,K,uv=scene();C=np.tile(np.eye(2)*.01,(4,1,1));rng=np.random.default_rng(42)
    # One shared camera-translation error, plus small independent pose error.
    common=np.zeros(24);common[3::6]=.001
    Cp=np.outer(common,common)+np.eye(24)*1e-12
    r=predict_point(T,K,np.arange(4),uv[:4],C,4,Cp)
    samples=[]
    for _ in range(120):
        noise=rng.multivariate_normal(np.zeros(24),Cp);poses=T.copy()
        for i in range(1,5):
            poses[i,:3,:3]=poses[i,:3,:3]@Rotation.from_rotvec(noise[6*(i-1):6*(i-1)+3]).as_matrix();poses[i,:3,3]+=noise[6*(i-1)+3:6*i]
        rr=predict_point(poses,K,np.arange(4),uv[:4]+rng.normal(0,.1,(4,2)),C,4,np.eye(24)*1e-15)
        assert rr['available'];samples.append(rr['mean'])
    empirical=np.cov(np.array(samples).T)
    np.testing.assert_allclose(np.diag(empirical),np.diag(r['covariance']),rtol=.35)


def epipolar_scene(translation=True):
    rng=np.random.default_rng(16);K=np.array([[200.,0,160],[0,200.,120],[0,0,1.]])
    points=rng.uniform([-2,-1,4],[2,1,8],(60,3));R=Rotation.from_rotvec([.02,-.03,.04]).as_matrix()
    tr=np.array([-.8,.03,.02]) if translation else np.zeros(3)
    target=np.einsum('ij,nj->ni',R,points)+tr
    uv=points[:,:2]/points[:,2,None]*200+[160,120];vt=target[:,:2]/target[:,2,None]*200+[160,120]
    return K,uv,vt,R


def test_gyro_epipolar_scores_new_point_and_rejects_bad_correspondence():
    K,uv,vt,R=epipolar_scene();model=fit_epipolar(K,uv[:-1],vt[:-1],R,np.eye(3)*.0001,pixel_sigma=.3)
    assert model['available']
    good=score_epipolar(model,uv[-1],vt[-1]);bad=score_epipolar(model,uv[-1],vt[-1]+[0,20])
    assert good['normalized_squared_error']<1e-6
    assert bad['normalized_squared_error']>9
    # Scoring the corrupted point never refits its own model.
    np.testing.assert_allclose(score_epipolar(model,uv[-1],vt[-1])['line'],good['line'])


def test_pure_rotation_does_not_invent_translation_certainty():
    K,uv,vt,R=epipolar_scene(False)
    model=fit_epipolar(K,uv,vt,R,np.eye(3)*.0001,pixel_sigma=.3)
    assert not model['available']


def test_common_rotation_uncertainty_is_marginalized_and_duplicate_ids_rejected():
    K,uv,vt,R=epipolar_scene()
    narrow=fit_epipolar(K,uv[:-1],vt[:-1],R,np.eye(3)*1e-8,pixel_sigma=.3)
    broad=fit_epipolar(K,uv[:-1],vt[:-1],R,np.eye(3)*1e-4,pixel_sigma=.3)
    assert narrow['available'] and broad['available']
    assert score_epipolar(broad,uv[-1],vt[-1])['variance']>=.99*score_epipolar(narrow,uv[-1],vt[-1])['variance']
    with pytest.raises(ValueError,match='unique'):
        fit_epipolar(K,uv,vt,R,np.eye(3)*1e-4,point_ids=np.zeros(len(uv),int))


def test_parallax_uses_provided_pixel_uncertainty_instead_of_nominal_sigma():
    K,uv,vt,R=epipolar_scene()
    broad=np.tile(np.eye(2)*400,(len(uv),1,1))
    model=fit_epipolar(K,uv,vt,R,np.eye(3)*1e-8,pixel_sigma=.1,
        source_covariances=broad,target_covariances=broad)
    assert not model['available'] and model['reason']=='insufficient_parallax'
