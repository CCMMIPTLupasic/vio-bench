from summary import *
from supplement import options
from geometry import calculate,fit
def check(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    np.testing.assert_allclose(calculate(n,limit=41),g[:41],atol=1.e-10)
    p=options(a,g,t,z)
    w=get_weights(t,z)
    for name in ['unshrunk','pixel']:
        target=p[name][0]
        q=solve(dict(a,s=target),t,w)
        validate(publish(a,q),np.load('paths/'+n+'-'+name+'-joint.npz')['p'])
        for k in [21,len(z)//2]:
            part=dict(a)
            for key in ('poses','gyro'):part[key]=a[key][:2*k+1]
            for key in ('cov','log','s'):part[key]=a[key][:k]
            end=a['stamps'].searchsorted(t[k],side='right')
            for key in ('stamps','acc'):part[key]=a[key][:end]
            u=options(part,g[:k],t[:k+1],z[:k])[name][0]
            np.testing.assert_allclose(u,target[:k],atol=1.e-10)
            v=get_weights(t[:k+1],z[:k])
            validate(solve(dict(part,s=u),t[:k+1],v),q[:2*k+1])
    for key in ['strict','split','unshrunk','pixel']:
        path=np.load('paths/'+n+'-'+key+'.npz')['p']
        cnt,v=independent(ref,path)
        row=matrix('results' if key in ['strict','split'] else 'supplement')[n,key]
        assert cnt==int(row['paired']) and abs(v-float(row['ape']))<1e-7
    print(n,len(z),'prefix checks passed',flush=True)
def main():
    rng=np.random.default_rng(42)
    V=rng.normal(size=(500,2))*3
    U=V*rng.uniform(3,25,size=(500,1))
    v=fit(U,V,.04*U-.7*V,np.arange(500)%4)
    # The Gaussian priors move even a noiseless solution slightly toward zero.
    # Check the regularized optimum separately from the known physical setting.
    H=np.diag([25.,.25]);b=np.zeros(2)
    for u,h in zip(U,V):
        J=np.column_stack([u,h]);y=.04*u-.7*h
        P=np.linalg.inv(.36*np.eye(2)+.09*np.outer(h,h))
        r=J.dot(v[:2])-y
        P/=1.+r.dot(P.dot(r))/4.
        H+=J.T.dot(P.dot(J));b+=J.T.dot(P.dot(y))
    np.testing.assert_allclose(v[:2],np.linalg.solve(H,b),atol=1.e-9)
    np.testing.assert_allclose(v[:2],[.04,-.7],rtol=1.e-3)
    print("Regularized estimate",v[:2])
    print('Synthetic scale and offset verified')
    m=matrix()
    for name in ['results','seeds','supplement','controls','inverse']:
        for row in read(name):
            assert row['paired']==m[row['route'],'strict']['paired']
            assert np.isfinite(float(row['ape']))
    print('Matches',int(col(m,'strict','paired').sum()))
    for n in ROUTES:check(n)
if __name__=='__main__':main()
