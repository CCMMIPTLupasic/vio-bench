from filters import *
from innovation import adapt
from explore import altered
from pathlib import Path
directory=Path(__file__).resolve().parent
traces=directory/'traces';traces.mkdir(exist_ok=True)
modes=('slow','fast','nominal','cal','limited','soft')
def estimate_all(z,h,modes=modes):
    return {k:adapt(z,h,k,q=.02 if k=='fast' else .005) for k in modes}
def delay(b,clock,sign,threshold=0.):
    idx=clock>0
    hit=np.flatnonzero(np.convolve((b[idx]*sign>threshold).astype(int),np.ones(3),mode='valid')>=3)
    return float(clock[idx][hit[0]+2]) if len(hit) else ''
def test(n,modes=modes,group='pilot'):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);N=len(d['t']);j=N//2
    t=d['edges'][1:]-d['edges'][j];s=depth(d)
    zz={sign:altered(d,sign) for sign in (-1,1)}
    variants=estimate_all(d['z'],d['h'],modes)
    sw={sign:estimate_all(z,d['h'],modes) for sign,z in zz.items()}
    out=[]
    for name,tr in variants.items():
        b=tr[:,0]
        if name in ('slow','fast'):
            np.testing.assert_allclose(b,kalman(d['z'],d['h'],True,q=.005 if name=='slow' else .02),atol=1.e-10)
        p=replay_cached(a,d,b,s)
        if name=='slow':e.validate(p,np.load(cache/f'{n}-depth_beta_kf.npz')['p'])
        if name=='fast':e.validate(p,np.load(cache/f'{n}-beta_0.02.npz')['p'])
        r=e.score(a,p); m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        for sign,key in [(-1,'longer'),(1,'shorter')]:
            x=sw[sign][name][:,0];r[key]=delay(x,t,sign)
            r[key+'_strong']=delay(x,t,sign,.005)
            r[key+'_correct']=float((sign*x[j:]>0).mean())
        np.savez_compressed(traces/f'{n}-{name}.npz',p=p,clean=tr,longer=sw[-1][name],shorter=sw[1][name],clock=t)
        out.append(dict(route=n,model=name,nQ=int(sum(tr[:,2]>0)),extra=float(sum(tr[:,2])),**r))
        print(n,name,round(r['ape'],5),sum(tr[:,2]>0),*[round(r[k],2) if r[k]!='' else '-' for k in ('longer','shorter')],flush=True)
    save(str(traces/f'{group}-{n}.csv'),out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(test,cams)),[])
    save('pilot.csv',out)
