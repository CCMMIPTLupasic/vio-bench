import torch,numpy as np,pytest
from types import SimpleNamespace
from tools.native_joint.revision_model import first_visible_index,RevisionModel
from tools.native_joint.revisions_torch import canonical_observations_torch

def test_unsorted_visibility_target_and_time():
    p=torch.tensor([1,1,1,1,2,2,3,3,4])
    t=torch.tensor([3,3,3,4,4,4,4,4,5])
    age=torch.tensor([6,5,4,7,5,7,4,4,7])
    visible=torch.tensor([1,1,0,1,1,0,1,1,0])[:,None].repeat(1,2)
    latest=torch.tensor([0,3,5,7,8])
    assert first_visible_index(p,t,age,visible,latest).tolist()==[1,3,5,6,8]
    assert not len(first_visible_index(p[:0],t[:0],age[:0],visible[:0],latest[:0]))
def test_replay_measurement_coordinates():
    for key in ('ct3','hold'):
        a=np.load('inputs/'+key+'.npz')
        x=a['coords']
        ids,j=np.nonzero(np.isfinite(x[:,:,0]))
        i,t,k,r=[torch.from_numpy(v.astype('int64')) for v in (a['meta']['source'][ids],a['meta']['target'][ids],a['meta']['point_id'][ids],a['meta']['target'][ids]+j)]
        xy=torch.from_numpy(x[ids,j])
        w=torch.ones_like(xy)
        o=canonical_observations_torch(i,t,k,xy,w,r,available_prediction=int(r.max()))
        m=object.__new__(RevisionModel)
        m.slam=SimpleNamespace(kk=k,jj=t)
        m.buffer=SimpleNamespace(raw_weights=w,prediction=r,canonical=lambda:o,motion=None)
        for policy in ('latest','first_visible'):
            m.coordinate_policy=policy
            _,_,_,v,raw=m.select(i,t,k,xy[None],w[None])
            expected=x[np.arange(len(x)),a['count']-1] if policy=='latest' else x[:,0]
            np.testing.assert_array_equal(v[0].numpy(),expected)
            assert raw.all()
            np.testing.assert_allclose(torch.sqrt(m.o.covariance_px2.diagonal(dim1=1,dim2=2).sum(1)).numpy(),a['meta']['uncertainty_px'],atol=1.e-5)
def test_epipolar_translation_axis():
    from direction import estimate
    rng=np.random.default_rng(42)
    x=np.c_[rng.normal(size=(64,2))*.25,np.ones(64)]
    t=np.array([.25,.04,-.3]);y=x+rng.uniform(.1,.3,(64,1))*t;y/=y[:,2,None]
    d=estimate(x,y,np.array([460.,460.]),np.ones(64),np.zeros(64,int),1)[0]
    assert abs(d@t)/np.linalg.norm(t)>1-1.e-10
