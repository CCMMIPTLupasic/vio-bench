import numpy as np,csv
from measure import *
def table(f):
    with open(f+'.csv')as io:return list(csv.DictReader(io))
def test_time():
    for n in names:
        a=load(n);v=np.load('validate/inputs/'+n+'.npz')
        assert a['time'][-1]<v['time'][0]
        np.testing.assert_allclose(np.diff(a['time']),.12,atol=.00001)
        assert np.all(a['fb']<.5)
        assert np.all((a['age']>0)&(a['age']<=30))
        max_age=np.zeros(len(a['points']),int)
        np.maximum.at(max_age,a['id'],a['age'])
        assert np.array_equal(max_age,np.bincount(a['id'],minlength=len(max_age)))
        assert len(np.unique(np.c_[a['id'],a['age']],axis=0))==len(a['id'])
def test_neighbors():
    for n in names:
        a=load(n);r,c=np.where(a['nn']>=0)
        obs=a['obs'][a['nn'][r,c]];p=a['points'][obs[:,0].astype(int)]
        assert (p[:,0]==a['s'][r]).all() and (obs[:,1]==a['t'][r]).all()
        d=norm(a['src'][r]-p[:,1:3])
        assert (d>0).all() and (d<=60).all()
def test_hold_out_center():
    a=load('m3ed')
    i=np.where((a['id']==35)&(a['age']==8))[0];idx=a['ix'][i]
    gyro=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    a['obs'][idx,2:4]+=np.array([10.,30.])
    for key in ('aff','hom','depth'):
        out=model(key,a,idx,a['nn'][i],gyro)
        np.testing.assert_allclose(out[:,:4],a[key][i,:4],atol=1.e-6)
        expected=norm(out[0,:2]-a["obs"][idx[0],2:4])/np.sqrt((.25+out[0,2]**2)*(1+out[0,3]))
        assert np.isclose(out[0,4],expected) and not np.isclose(out[0,4],a[key][i,4][0])
def test_synthetic():
    # Pixel-perfect affine and projective model, translation using metric depths.
    rng=np.random.default_rng(42);x=rng.uniform(-25,25,(1,16,2));p=np.array([[311.,203.]])
    q=np.ones((1,16),bool)
    for k in ('aff','hom'):
        y=p+(x@np.array([[.9,.05],[-.1,1.08]]))/(1+(.002*x[:,:,:1] if k=='hom' else 0))
        v,_,_,ok=solve_local(k,x,y,q,p)
        assert ok[0];np.testing.assert_allclose(v,p,atol=.0001)
    rho=rng.uniform(.03,.16,(1,17));src=np.concatenate([p[:,None],p[:,None]+x],1)
    f=530.;pp=np.array([320,200])
    X=np.dstack([(src-pp)/f,np.ones_like(rho)])+rho[:,:,None]*[.21,.17,-.5]
    y=X[:,:,:2]/X[:,:,2:]*f+pp
    v,_,_,ok=solve_local('depth',x,y[:,1:],q,p,(np.eye(3)[None],rho,src,f,pp))
    assert ok[0];np.testing.assert_allclose(v,y[:,0],atol=.0001)
def test_ranking():
    g=np.array([3,3,3,2,2]);s=np.array([0.,1.,1.,2.,0.]);b=np.array([0,1,0,0,1],bool)
    assert within(g,s,b)==.5
    for v in table('validate/global'):
        assert int(v['N'])<=int(v['dense_available'])
        if int(v['comparisons'])>0:assert 0<=float(v['local'])<=1
def test_history():
    a=load('sand');h=transverse(a);prev=past(a,h)
    for i in np.arange(0,len(h),157):
        key=(a['id']==a['id'][i])&(a['t']<a['t'][i])
        assert prev[i]==max([0]+list(np.nan_to_num(h[key])))
def test_graph():
    rows=sum((table('validate/'+f)for f in ('nav','transfer','age_control')),[])
    for w in ('9','30'):
        for n in names:
            r=[u for u in rows if u['window']==w and u['route']==n]
            assert len(r)==8 and all(u['frames']=='84' and float(u['step'])<1e-5 for u in r)
            assert len(set((u['N'],u['edges'])for u in r))==1
