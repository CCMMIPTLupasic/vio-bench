import numpy as np
from collections import Counter
from tools.joint_heading.test_solver import synthetic
from tools.joint_heading.packet import validate
from tools.joint_heading.config import Config
from tools.track_geometry.policy import Policy
from tools.track_geometry.scoring import compute_scores,spatial_folds


def rich_packet():
    p=synthetic();rng=np.random.default_rng(42);P=rng.uniform([-2,-1,4],[2,1,8],(45,3));F=len(p.timestamps_s);fs=np.repeat(np.arange(F),len(P));ids=np.tile(np.arange(len(P)),F)
    uv=[];rho=[]
    for frame,pid in zip(fs,ids):
        z=p.seed_Twc[frame,:3,:3].T@(P[pid]-p.seed_Twc[frame,:3,3]);uv.append(z[:2]/z[2]*200+[160,120]);rho.append(1/z[2])
    a=dict(p.data,obs_frame=fs,point_ids=ids,uv=np.array(uv),rho=np.array(rho),rho_precision=np.full(len(fs),1e5),
        is_query=fs==0,available_after_s=p.timestamps_s[fs],confidence=np.where(fs==0,np.nan,.9))
    return validate(a,dict(p.metadata))


def test_current_target_is_absent_from_its_pose_and_point_prediction():
    p=rich_packet();cfg=Config.from_dict({'max_nfev':40});policy=Policy(folds=2,spatial_cell_px=8,ransac_trials=8)
    first=compute_scores(p,cfg,policy,methods=('multiview',))
    chosen=next(i for i,row in enumerate(first['metadata']['diagnostics']) if row['multiview'].get('available') and p.obs_frame[i]==4)
    a={k:v.copy() for k,v in p.data.items()};a['uv'][chosen]+=[20.,-15.];bad=validate(a,dict(p.metadata))
    second=compute_scores(bad,cfg,policy,methods=('multiview',))
    x=first['metadata']['diagnostics'][chosen]['multiview'];y=second['metadata']['diagnostics'][chosen]['multiview']
    np.testing.assert_allclose(x['mean'],y['mean'],atol=1e-10)
    assert second['multiview'][chosen]<first['multiview'][chosen]


def test_spatial_neighbors_share_fold_and_unavailable_scores_are_explicit():
    p=rich_packet();fold=spatial_folds(p,Policy());query=np.flatnonzero(p.is_query)
    groups={}
    for i in query:
        key=(int(p.obs_frame[i]),*np.floor(p.uv[i]/32).astype(int))
        if key in groups:assert fold[int(p.point_ids[i])]==groups[key]
        groups[key]=fold[int(p.point_ids[i])]
    scores=compute_scores(p,Config(),Policy(ransac_trials=8),methods=('gyro',))
    assert np.all(scores['multiview']==1)
    assert any(d['multiview']['reason']=='disabled' for d in scores['metadata']['diagnostics'])
    assert np.all(scores['available_after_s']>=p.timestamps_s[-1])
