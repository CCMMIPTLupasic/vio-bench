from aggregate import *
from features import build,visual,hf
def tests():
    rng=np.random.default_rng(108)
    K=np.array([[520,0,320],[0,525,245],[0,0,1.]])
    R=Rotation.from_rotvec([.02,-.04,.01]).as_matrix();t=np.array([.15,.22,-.31])
    pts=rng.uniform([-1,-1,2.5],[1,1,7],size=(100,3))
    def px(x):return x[:,:2]/x[:,2:]*K.diagonal()[:2]+K[:2,2]
    q=np.column_stack([np.zeros((100,2)),px(pts),px(pts.dot(R.T)+t),1/pts[:,2]])
    a,b=visual(q,K)
    np.testing.assert_allclose(a,R,atol=1.e-7);np.testing.assert_allclose(b,-R.T.dot(t),atol=1.e-7)
    time=np.cumsum(rng.uniform(.002,.003,50000))
    noise=rng.normal(size=(len(time),3))
    p=hf(time,noise,0,time[-1]);u=hf(time,noise+time[:,None]*3+7,0,time[-1])
    np.testing.assert_allclose(p,u,atol=1.e-8)
    np.testing.assert_allclose(p,1.538,rtol=.03)
    print('Synthetic motion, camera convention, irregular IMU interpolation OK')
def audit(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    f=np.load('features/'+n+'.npz');edges,z=f['edges'],f['z']
    w=get_weights(edges,z)
    q=solve(a,edges,w)
    validate(publish(a,q),np.load('paths/'+n+'-split.npz')['p'])
    missing=~np.isfinite(z[:,:,0]).all(1)
    assert np.all(w[missing,:2]==1.)
    for k in (21,len(z)//2):
        t,x=build(n,limit=k)
        np.testing.assert_allclose(x,z[:k],atol=1.e-9)
        v=get_weights(t,x)
        np.testing.assert_allclose(v,w[:k],atol=1.e-9)
        part=dict(a)
        for key in ('poses','gyro'):part[key]=a[key][:2*k+1]
        for key in ('cov','log','s'):part[key]=a[key][:k]
        end=a['stamps'].searchsorted(t[-1],side='right')
        for key in ('stamps','acc'):part[key]=a[key][:end]
        validate(solve(part,t,v),q[:2*k+1])
    s=matrix()
    for (r,m),row in s.items():
        if r!=n:continue
        y=np.load('paths/'+n+'-'+m+'.npz')
        p=y['p']
        cnt,v=independent(ref,p)
        np.testing.assert_array_equal(p[:,0],ref['live'][:,0])
        assert cnt==int(row['paired']) and abs(v-float(row['ape']))<1e-7
        assert np.all((y['w']>=.25)&(y['w']<=4.))
    for file in ('seeds','controls','coverage'):
        for (r,m),row in matrix(file).items():
            if r==n:assert row['paired']==s[n,'strict']['paired']
    print(n,len(z),'packets OK',flush=True)
if __name__=='__main__':
    tests()
    for n in ROUTES:audit(n)
    print('Total GT matches:',int(col(matrix(),'split','paired').sum()))
