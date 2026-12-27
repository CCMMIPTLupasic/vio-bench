import torch,numpy as np
from common_shift import offsets,randomize_cells
from peer import cohort_scores
from rays import ray_error,rotations
from scipy.spatial.transform import Rotation

def test_block_matrix():
    torch.manual_seed(1612)
    M=torch.randn((57,3,3),dtype=torch.float64)
    e=torch.randn((57,3),dtype=M.dtype)
    w=torch.rand(57,dtype=M.dtype)
    w[:4]=0
    key=torch.arange(len(w))%12
    u=offsets(M,e,w,key,2.)
    for k in key.unique():
        idx=key==k
        A=(M[idx,:,:2]*w[idx,None,None].sqrt()).reshape(-1,2)
        b=(e[idx]*w[idx,None].sqrt()).reshape(-1)
        ref=torch.linalg.solve(.5*torch.eye(2)+A.T@A,A.T@b)
        torch.testing.assert_close(u[idx],ref.expand(idx.sum(),2))
        baseline=6*torch.log1p(e[idx].square().sum(1)/4)
        after=6*torch.log1p((e[idx]-M[idx,:,:2]@ref).square().sum(1)/4)
        assert torch.isfinite(after-baseline).all()

def test_permutation():
    q=torch.arange(117)
    label=q%9; frame=q%4;active=q%5>0
    new=randomize_cells(label,frame,active,q)
    assert (new!=label).sum()>10
    for f in frame.unique():
        for flag in (True,False):
            pick=(frame==f)&(active==flag)
            assert torch.equal(label[pick].sort().values,new[pick].sort().values)

def test_assignments():
    g=torch.Generator().manual_seed(8)
    q=torch.rand((11,100),generator=g)*.4+.6
    pos=torch.rand((11,100,2),generator=g)*150
    valid=torch.rand((11,100),generator=g)>.1
    for mode in ('peergate','count','shuffled','peersoft','softshuffle'):
        y=cohort_scores(q,pos,valid,mode,g)
        if mode in ('peergate','peersoft'): base=y
        torch.testing.assert_close(y.sort(1).values,base.sort(1).values)
        assert (y[~valid]==1).all()
        assert (y[valid&(q<.85)]==0).all()

def test_rays():
    K=np.array([[400.,0.,320.],[0.,400.,200.],[0.,0.,1.]])
    rng=np.random.default_rng(128)
    X=rng.normal(size=(80,3));X[:,2]+=6.
    R=Rotation.from_rotvec([.08,-.05,.03]).as_matrix()
    t=np.array([.1,-.05,.5])
    def proj(x):
        v=np.einsum('ij,kj->ki',K,x)
        return v[:,:2]/v[:,2:]
    a=proj(X)
    b=proj(np.einsum('ij,kj->ki',R,X)+t)
    e,n,axis,_=ray_error(a,b,np.ones(len(X)),K,R)
    np.testing.assert_allclose(e,0.,atol=1.e-8)
    assert abs(t@axis)/np.linalg.norm(t)>1-1.e-10
    b[0]+=n[0]*9
    e,*_=ray_error(a,b,np.ones(len(X)),K,R)
    assert abs(e[0])>7 and np.median(abs(e))<.2

def test_causality():
    ts=np.arange(501)*.005
    rates=np.ones((len(ts),3))*.1
    clock=np.arange(11)*.1
    a,g=rotations(clock,None,np.eye(4),ts,rates)
    rates[ts>=1]+=10
    b,_=rotations(clock,None,np.eye(4),ts,rates)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(a[-1],Rotation.from_rotvec([.1]*3).as_matrix(),atol=1.e-8)
    assert not g.any()

def test_mass_conservation():
    from density import discount
    q=torch.arange(151)
    pair=q//57
    col=q%57
    g=torch.Generator().manual_seed(7)
    w=torch.rand((151,),generator=g)
    w[::5]=0
    pos=torch.rand((151,2),generator=g)*300.
    a=discount(pos,pair,col,57,w,'redundancy')
    assert a.max()<=1 and a.min()>0
    for name in ['scalar','permute','normalized']:
        alt=discount(pos,pair,col,57,w,name)
        for k in pair.unique():
            mask=(pair==k)
            ref=w if name=='normalized' else w*a
            torch.testing.assert_close((w*alt)[mask].sum(),ref[mask].sum())

def test_identical_measurements():
    from density import discount
    q=torch.arange(8)
    out=discount(torch.zeros((8,2)),torch.zeros_like(q),q,8,torch.ones(8),'redundancy')
    torch.testing.assert_close(out,torch.full((8,),1/(1+7*.78)))

def test_guard():
    from types import SimpleNamespace
    from adaptive import enter
    x=torch.zeros(11,dtype=torch.long)
    m=SimpleNamespace(kk=x,ii=x,jj=torch.ones_like(x),raw=torch.ones((11,2)),membership=torch.ones(11),summary={})
    q=torch.ones(11);q[0]=.8
    assert enter(m,q,'singleGuard')==0
    m.raw[-1]=0.
    assert enter(m,q,'singleGuard')==1
    assert enter(m,q,'singleRamp')==.5
    m.raw[:]=0
    assert enter(m,q,'singleGuard')==0 and m.gating['updates']==4

def test_direction_perfect_and_sign():
    from direction import estimate
    from triangulate import inverse
    rng=np.random.default_rng(42)
    X=rng.normal(size=(35,3))
    X[:,2]+=6
    R=Rotation.from_rotvec([.08,-.05,.03]).as_matrix()
    t=np.array([.1,-.05,.5])
    K=np.array([[400.,0.,320.],[0.,400.,200.],[0.,0.,1.]])
    def proj(x):
        v=np.einsum('ij,kj->ki',K,x)
        return v[:,:2]/v[:,2:]
    a=proj(X)
    b=proj(np.einsum('ij,kj->ki',R,X)+t)
    inv,e,_=inverse(a,b,K,R,t)
    np.testing.assert_allclose(inv,1./X[:,2],atol=1.e-10)
    np.testing.assert_allclose(e,0.,atol=1.e-9)
    for kind in ('diagonal','correlated','density'):
        fitted=estimate(a,b,K,R,-t/np.linalg.norm(t),np.ones(len(X)),np.full((len(X),len(X)),.3),kind)
        assert abs(fitted@t)/np.linalg.norm(t)>1.-1.e-9

def test_density_matches_run_and_isolated_implementation():
    import sys,zipfile
    from labels import d
    sys.path.insert(0,str(d.parents[4]/'vio-track-influence'))
    from tools.track_influence.spatial import normalized_factors
    from density import discount
    with zipfile.ZipFile(d/'n6.zip') as z:
        assert (d/'density.py').read_text().split('def value(')[0].split('def discount(')[1] in z.read('hook.py').decode()
    pair=torch.arange(2500)//100
    xy=torch.rand(2500,2)*200
    mass=torch.rand(2500)
    mass[mass<.15]=0.
    slot=torch.arange(2500)%100
    a=normalized_factors(xy,pair,slot,100,mass)
    b=discount(xy,pair,slot,100,mass,'singleNormalized')
    torch.testing.assert_close(a,b,rtol=0,atol=0)
