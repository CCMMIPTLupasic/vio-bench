from run import *
from stats_more import read,splits
from scipy.optimize import least_squares
def test_causal(monkeypatch):
    monkeypatch.chdir(ROOT/'first')
    a=load('sand');a.pop('gt')
    states=signals(a)[1]['split'][1]
    sel=a['age']==4
    a['target'][sel]+=25
    changed=signals(a)[1]['split'][1]
    np.testing.assert_array_equal(states[a['age']<=4],changed[a['age']<=4])
    assert np.max(abs(states-changed))>.001
def test_static_scene():
    # Compare the custom Schur solver against an independent dense residual solve.
    rng=np.random.default_rng(42)
    n=16;f=np.array([520.,520.]);B=60.
    d=rng.uniform(3,10,n);src=np.c_[rng.uniform(-.35,.35,(n,2)),np.ones(n)]
    R=Rotation.from_rotvec([[0,0,0],[.01,-.02,0],[.01,-.04,0]])
    truth=np.array([[0,0,0],[.05,.01,.23],[.10,.01,.51]])
    i=np.array([0,0]);j=np.array([1,2]);ix=np.repeat([0,1],n);ids=np.tile(np.arange(n),2)
    x=R[j[ix]].inv().apply(src[ids])
    def X(p,dis):return x-R[j[ix]].inv().apply(p[j[ix]])*dis[ids,None]/B
    z=X(truth,d);y=z/z[:,2:];y[:,:2]+=rng.normal(0,.1,(2*n,2))/f
    dt=d[ids]/z[:,2]+rng.normal(0,.12,2*n)
    dt[:7]=0;ok=dt>0
    d0=d+rng.normal(0,.1,n);w=rng.uniform(.4,1,len(ix))
    est=np.empty(len(ix))
    p,stats=joint(i,j,ix,x,y,R,d0[ids]/B,f,B,w,truth,ids,estimated=est,repeat=dt)
    def residual(v):
        disp=v[6:];z=X(np.vstack((np.zeros(3),v[:6].reshape(2,3))),disp)
        b=np.sum(((z[:,:2]-z[:,2:]*y[:,:2])*f)**2,axis=1)
        dr=(dt[ok]*z[ok,2]-disp[ids[ok]])/.5
        return np.r_[np.sqrt(w*np.log1p(b)),(disp-d0)/.5,np.sqrt(np.log1p(dr**2)/np.bincount(ids[ok])[ids[ok]])]
    test=least_squares(residual,np.r_[truth[1:].ravel(),d0],ftol=1.e-11,xtol=1.e-11)
    np.testing.assert_allclose(np.r_[p[1:].ravel(),est[:n]],test.x,atol=2.e-5)
    np.testing.assert_allclose(stats['cost'],2*test.cost,atol=1.e-6)
def test_paired():
    for s in splits+['fresh','fresh2']:
        rows=sum([read(s+'/'+k)for k in ('out','controls','extra','duplicate')],[]) if s in splits else read(s+'/fresh')
        for line in (ROOT/s/'clips.txt').read_text().split():
            n=line.split(':')[0];r=[v for v in rows if v['route']==n]
            assert len(r)==(10 if s in splits else 5)
            assert len({v['frames']for v in r})==1
            assert all(float(v['step'])<1.e-5 and float(v['cost'])<=float(v['initial']) and np.isfinite(float(v['ape'])) for v in r)
            if s in splits:
                ref=next(v for v in read(s+'/shared') if v['route']==n and v['method']=='shared_shift')
                np.testing.assert_allclose(float(r[0]['ape']),float(ref['ape']),atol=1.e-6)
def test_separation():
    seen={}
    for s in splits+['fresh','fresh2']:
        for line in (ROOT/s/'clips.txt').read_text().split():
            name,start,num=line.split(':')
            frames=set(range(int(start),int(start)+int(num)))
            used=seen.setdefault(name,set())
            assert not used.intersection(frames)
            used.update(frames)
