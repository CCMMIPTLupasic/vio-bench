"""Inject known perturbations in the inputs of the optical estimator only."""
from experiment import *
from geometry import project,fit,FB
def trial(n):
    a,g,t,z=load(n);o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    rng=np.random.default_rng(349)
    L=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    out=[]
    for j in range(len(g)):
        if L[j]<.05 or not np.isfinite(g[j,0]):continue
        r=groups[j];r=r[(r[:,6]>0.)&np.isfinite(r).all(1)].astype(float)
        U,V,y=project(a['poses'][2*j:2*j+3],r,o['K'],o['T'],FB[n])
        group=2*np.minimum(r[:,0],r[:,1])+(r[:,0]>r[:,1])
        keep=np.linalg.norm(U,axis=1)>6
        U,V,y,group=[x[keep] for x in (U,V,y,group)]
        base=fit(U,V,y,group)
        np.testing.assert_allclose(base,g[j],atol=1.e-9)
        if abs(base[0])>=.30 or abs(base[1])>=4 or base[6]<3 or base[7]<20:continue
        def add(kind,e,q):
            # Add q pixels to observed disparity, multiply body displacement by 1+e.
            # B is the projected body displacement derivative per px. V includes the arm.
            B=U/(r[keep,6,None]*FB[n])
            dU=U*e+B*(1+e)*q
            new=fit(U+dU,V+B*e,y-U*e-(V+B*e)*q,group)
            s=(1+new[0])/(1+base[0])-1
            d=new[1]/max(1.e-6,1+new[0])-base[1]/(1+base[0])
            out.append(dict(route=n,packet=j,kind=kind,scale=s,beta=d,expected=1/(1+e)-1,px=-float(np.mean(q)),
                delta_se=new[2]-base[2],valid=int(abs(new[0])<.3 and abs(new[1])<4 and new[6]>=3 and new[7]>=20)))
        add('short',-.05,0.);add('long',.05,0.)
        add('depth+',0.,.5);add('depth-',0.,-.5)
        add('combined',-.05,.5)
        err=rng.normal(size=(len(U),1));err=(err-err.mean())/err.std()
        add('white',0.,err*.5)
    print(n,len(out)//6,flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(trial,ROUTES),[])
    save('stress.csv',out)
