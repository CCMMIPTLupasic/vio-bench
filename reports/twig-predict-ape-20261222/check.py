from shared import *
from analysis_rows import table
from scipy.optimize import least_squares
from batch import splits
def test_disjoint():
    for n in names:
        stamps=[np.load(Path(split)/'inputs'/(n+'.npz'))['time']for split in splits]
        assert len(np.unique(np.concatenate(stamps)))==336
        for t in stamps:np.testing.assert_allclose(np.diff(t),.12,atol=2.e-6)
def test_forecast_does_not_read_current_measurement(monkeypatch):
    monkeypatch.chdir('first')
    a=load('m3ed')
    d,N,ok=prior(a)
    for t in (12,37,54):
        changed=a['t']>=t
        b=dict(a,target=a['target'].copy(),depth=a['depth'].copy())
        b['target'][changed]+=100
        b['depth'][changed]=np.nan
        for new,old in zip(prior(b),(d,N,ok)):
            np.testing.assert_array_equal(new[a['t']<=t],old[a['t']<=t])
    assert (d[a['age']==1]==0).all()
    np.testing.assert_allclose(norm(N[ok]),1.)
    np.testing.assert_allclose(abs(d[ok]),transverse(a)[np.array([np.where((a['id']==a['id'][k])&(a['t']==a['t'][k]-1))[0][0]for k in np.flatnonzero(ok)])],atol=1.e-6)
def test_identical_graphs():
    for split in splits:
        records={k:table(split+'/'+k+'.csv') for k in ('results','diagnosis','shared','uncertain','sign')}
        for n in names:
            r=[x for v in records.values()for x in v if x['route']==n]
            assert len(set(q['frames']for q in r))==1
            assert all(np.isfinite(float(q['ape']))and float(q['step'])<1.e-5 for q in r)
            m={q['method']:q for q in reversed(r)}
            assert int(m['shared']['disparities'])<int(m['per_obs']['disparities'])==int(m['age']['N'])
            for k in ('shared','shared_lag','shared_shift','per_obs'):
                assert float(m[k]['cost'])<=float(m[k]['initial'])
            for k in ('matched','handoff','half'):
                assert np.isclose(float(m[k]['mass']),float(m['age']['mass']))
def test_joint_against_dense_reference():
    # Five 3D points in two target images, each with a single noisy disparity.
    rng=np.random.default_rng(815)
    m=5
    i=np.array([0,0]);j=np.array([1,2]);ix=np.repeat([0,1],m)
    R=Rotation.identity(3);f=np.array([520.,520.]);B=60.
    d=np.array([4.,5.,6.,8.,12.]);ids=np.tile(np.arange(m),2)
    true=np.array([[0.,0.,0.],[.12,.01,.23],[.25,.04,.5]])
    x=np.c_[rng.uniform(-.45,.45,(m,2)),np.ones(m)][ids]
    q=x-true[j[ix]]*d[ids,None]/B
    y=q/q[:,2:];y[:,:2]+=rng.normal(0,.1,(2*m,2))/f
    d0=d+rng.normal(0,.12,m)
    w=rng.uniform(.8,1.,2*m)
    init=true*.98
    p,stats=joint(i,j,ix,x,y,R,d0[ids]/B,f,B,w,init,ids)
    def exact(z):
        pos=np.vstack([np.zeros((1,3)),z[:6].reshape(2,3)])
        v=x-pos[j[ix]]*z[6:][ids,None]/B
        err=f*(v[:,:2]-v[:,2:]*y[:,:2])
        loss=dot(err,err)
        return np.r_[(err*np.sqrt(w*np.log1p(loss)/np.maximum(loss,1e-14))[:,None]).ravel(),(z[6:]-d0)/.5]
    sol=least_squares(exact,np.r_[init[1:].ravel(),d0],ftol=1e-13,xtol=1e-13,gtol=1e-13)
    np.testing.assert_allclose(sol.x[:6],p[1:].ravel(),atol=1e-5)
    assert np.isclose(stats['cost'],sol.cost*2,rtol=1e-6)
def test_saved_ages(monkeypatch):
    monkeypatch.chdir('first')
    recorded=curve()
    observed=[]
    for n in names:
        a=load(n);z=transverse(a)
        h=np.maximum(np.nan_to_num(z),past(a,z))
        w=1/(1+(h/2)**2)
        observed.append([w[(a['age']==j)&(a['rho']>0)].mean()for j in range(1,10)])
    np.testing.assert_allclose(np.mean(observed,axis=0),recorded[1:10],atol=1e-10)
