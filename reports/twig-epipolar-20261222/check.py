from model import *
from scipy.optimize import least_squares
def test_precision_for_tracks_with_gaps():
    ids=np.array([5,1,1,3,5,5,3]);age=np.array([1,1,4,2,2,6,7])
    T,blocks=history(ids,age)
    Z=np.linspace(.7,1.3,7);weight=np.linspace(.3,.9,7)
    W=marginal(blocks,weight,Z,.28)
    A=np.diag(weight);B=np.diag(Z)
    H=B@A@B+(T.T@T).toarray()/.28**2
    exact=A-A@B@np.linalg.solve(H,B@A)
    np.testing.assert_allclose(W.toarray(),exact,atol=1.e-10)
def test_dense():
    rng=np.random.default_rng(42)
    m=6;i=np.zeros(3,int);j=np.arange(1,4);ix=np.repeat(np.arange(3),m)
    R=Rotation.identity(4);f=np.array([520.,520.]);B=60.
    d=np.array([4.,5.,6.,8.,12.,16.]);ids=np.tile(np.arange(m),3)
    true=np.array([[0.,0.,0.],[.12,.01,.23],[.25,.04,.5],[.32,.06,.65]])
    x=np.c_[rng.uniform(-.45,.45,(m,2)),np.ones(m)][ids]
    q=x-true[j[ix]]*d[ids,None]/B
    y=q/q[:,2:]
    y[:,:2]+=np.cumsum(rng.normal(0,.15,(3,m,2)),axis=0).reshape(-1,2)/f
    d0=d+rng.normal(0,.12,m)
    w=rng.uniform(.8,1.,3*m)
    init=true*.98
    p,dd,b,stats=joint(i,j,ix,x,y,R,d0[ids]/B,f,B,w,init,ids,j[ix],.28)
    def exact(z):
        pos=np.vstack([np.zeros((1,3)),z[:9].reshape(3,3)])
        v=x-pos[j[ix]]*z[9:9+m][ids,None]/B
        offset=z[9+m:].reshape(-1,2)
        err=f*(v[:,:2]-v[:,2:]*y[:,:2])+v[:,2:]*offset
        loss=dot(err,err)
        prior=np.diff(np.concatenate([np.zeros((1,m,2)),offset.reshape(3,m,2)]),axis=0)
        return np.r_[(err*np.sqrt(w*np.log1p(loss)/np.maximum(loss,1e-14))[:,None]).ravel(),(z[9:9+m]-d0)/.5,prior.ravel()/.28]
    sol=least_squares(exact,np.r_[init[1:].ravel(),d0,np.zeros(6*m)],ftol=1e-13,xtol=1e-13,gtol=1e-13)
    np.testing.assert_allclose(sol.x,np.r_[p[1:].ravel(),dd,b.ravel()],atol=1.5e-5)
    assert np.isclose(stats['cost'],sol.cost*2,rtol=1e-7)
def test_depth_ambiguity():
    Z=5;B=.30;f=500
    observed=np.array([-f*B/Z+10,6])
    np.testing.assert_allclose(observed-[-f*B/7.5,0],[0,6])
    for h in [3,5,7.5,20]:
        assert (observed-[-f*B/h,0])[1]==6
def test_results():
    from summarize import rows
    out=rows('ape.csv')
    assert len(out)==24 and sum(x['poses']=='84' for x in out)==17
    for s in ('first','second','test','confirm'):
        records=rows(s+'/motion.csv')
        assert len(records)==12
        for r in records:assert float(r['cost'])<=float(r['initial']) and float(r['step'])<1.e-5
