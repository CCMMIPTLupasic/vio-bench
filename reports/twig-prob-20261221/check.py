"""Cross-check numerical updates, identifiability, coverage and causal execution."""
from gain import *
from memory import temporal
from colored import infer
from summary import read
from probabilistic import update
from scipy.stats import norm
from test_memory import AdaptivePrior
from trajectory import poses

def check_posterior():
    rng=np.random.default_rng(42)
    c=json.load(open('parameters.json'))
    for i in range(100):
        x=rng.normal(size=3)
        B=rng.normal(size=(3,3))
        P=B@B.T
        w,z=rng.normal(size=2)
        sg,sv=np.exp(rng.normal(size=2))
        m,V,p,nll=update(x,P,w,z,sg,sv,c)
        prior=np.r_[x,0.];cov=np.zeros((4,4));cov[:3,:3]=P;cov[3,3]=sg*sg
        h=np.array([1.,w,1.,1.-c['share']])
        a=[];b=[];L=[]
        for prob,s in [(1-c['p'],sv),(c['p'],sv*c['r'])]:
            H=np.linalg.inv(cov)+np.outer(h,h)/(s*s)
            q=np.linalg.solve(H,np.linalg.solve(cov,prior)+z*h/(s*s))
            a.append(q);b.append(np.linalg.inv(H))
            L.append(prob*norm.pdf(z,h@prior,np.sqrt(h@cov@h+s*s)))
        mean=np.average(a,weights=L,axis=0)
        var=np.average([v+np.outer(q-mean,q-mean)for q,v in zip(a,b)],weights=L,axis=0)
        np.testing.assert_allclose(m,mean,atol=1.e-7)
        np.testing.assert_allclose(V,var,atol=1.e-7)
        np.testing.assert_allclose(nll,-np.log(sum(L)),atol=1.e-8)
    print('100 posterior comparisons passed')

def verify(n):
    o,raw,c=data(n)
    cfg=json.load(open('memory.json'))
    assert 'truth' not in o
    A=infer(o,c,**cfg);B=temporal(o,c,**cfg)
    np.testing.assert_allclose(infer(o,c,0.,1.),estimate(o,c),rtol=0.,atol=1.e-9)
    np.testing.assert_allclose(A[:,9],B[:,4],atol=1.e-9)
    valid=np.isfinite(A[:,0]);np.testing.assert_allclose(A[valid,3],B[valid,1],atol=1.e-10)
    swapped=dict(c,v_sd=c['b_sd'],b_sd=c['v_sd'])
    D=infer(o,swapped,**cfg)
    np.testing.assert_allclose(D[:,9],A[:,9],atol=1.e-9)
    np.testing.assert_allclose(D[:,2]+D[:,4],A[:,2]+A[:,4],atol=1.e-10)
    ref=dict(np.load('inputs/'+n+'-ref.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    for k in (len(raw)//3,2*len(raw)//3):
        q={name:v[:k]for name,v in o.items()}
        np.testing.assert_allclose(A[:k],infer(q,c,**cfg),atol=1.e-12)
        np.testing.assert_allclose(B[:k],temporal(q,c,**cfg),atol=1.e-12)
    full=poses(ref,inc,AdaptivePrior(B[:,1]))[0]
    sub=poses(dict(ref,pre=ref['pre'][:k+1]),inc[:k],AdaptivePrior(B[:k,1]))[0]
    np.testing.assert_array_equal(full[:k+1],sub)
    base=next(float(r['ape'])for r in read('pilot')if r['route']==n and r['model']=='standard')
    original=next(float(r['ape'])for r in read('additional')if r['route']==n and r['model']=='continuous'and int(r['seed'])==421 and float(r['start'])==0.)
    assert abs(base-original)<1.e-7
    print(n,'passed',flush=True)
    return dict(route=n,mean_delta=np.nanmean(D[:,0]-A[:,0]),accumulated_deg=np.nansum((D[:,0]-A[:,0])*o['dt']),nll_difference=np.nanmax(abs(D[:,9]-A[:,9])))
if __name__=='__main__':
    check_posterior()
    with ProcessPoolExecutor(max_workers=2)as pool:save('swap_ar.csv',list(pool.map(verify,ROUTES)))
