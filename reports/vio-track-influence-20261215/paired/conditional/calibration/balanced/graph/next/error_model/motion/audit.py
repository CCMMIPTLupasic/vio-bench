from estimate import *
def one(rows,**kw):
    r=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    assert len(r)==1,kw
    return r[0]
def synthetic():
    # Independent dense reference for the random walk including its unfixed intercept.
    rng=np.random.default_rng(42)
    n=48
    t=np.arange(n)*.5
    x=rng.normal(size=n)
    speed=rng.uniform(.25,3.,n)
    X=np.column_stack([x,x*speed,rng.normal(size=n)])
    y=X@np.array([.03,-.01,.003])+np.cumsum(rng.normal(scale=.00015,size=n))
    y[10]+=.04
    z=np.column_stack([t-.5,t,X,y,speed])
    walk=.0002
    p,_=estimate(z,'kcd',walk)
    F=np.column_stack([np.eye(n),X])
    penalty=np.zeros((n+3,n+3))
    L=np.diff(np.eye(n),axis=0)
    penalty[:n,:n]=np.einsum('ki,kj->ij',L,L)/(walk**2*.5)
    penalty[n:,n:]=np.diag(1/default_sd**2)
    a=np.r_[np.full(n,np.median(y)),np.zeros(3)]
    for _ in range(6):
        res=y-np.einsum('ij,j->i',F,a)
        scale=max(.001,1.4826*np.median(abs(res)))
        w=1/np.sqrt(1+(res/(1.5*scale))**2)
        H=np.einsum('ni,n,nj->ij',F,w,F)+scale**2*penalty
        a=np.linalg.solve(H,np.einsum('ni,n,n->i',F,w,y))
    np.testing.assert_allclose(p,a[-4:],atol=1.e-10,rtol=0.)
    # With one speed the two explanatory columns must be collinear.
    z[:,6]=2.
    z[:,3]=2*z[:,2]
    assert abs(stats(z)['corr']-1)<1.e-12
def check():
    synthetic()
    summary=[]
    for n in routes:
        for v in ['main','wide']:
            tag=n+'-'+v
            data=read(tag+'-results.csv')
            guard=one(read(tag+'-guard.csv'),threshold=3.0,repeats=2)
            baseline=one(read('reference.csv'),ds=n,variant=v,metric='ape')
            assert len(data)==8 and len(set((x['poses'],x['paired']) for x in data+[guard]))==1
            for key in ('linear','checked'):
                assert abs(float(one(data,model=key)['ape'])-float(baseline[key]))<2.e-7
            for metric in ['ape','end','p95']:
                values={row['model']:float(row[metric]) for row in data}
                assert np.isfinite(list(values.values())).all()
                summary.append(dict(ds=n,variant=v,metric=metric,**values,guard=guard[metric]))
            if not int(guard['active']):
                q=np.load(tag+'-guard.npz')['p'];r=np.load(folder.parent/(tag+'-checked.npz'))['p']
                np.testing.assert_allclose(q,r,atol=2.e-7,rtol=0.)
    write('summary.csv',summary)
    print('Dense random walk solution, 12 paired controls and timestamps verified.')
if __name__=='__main__':check()
