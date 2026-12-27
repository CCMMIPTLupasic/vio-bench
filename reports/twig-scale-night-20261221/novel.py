from response import *
import confirm
dst=Path('novel');dst.mkdir(exist_ok=True)
types=('half','depth','moving','radial','mixed','noise')
def scenario(n,kind,rep,sign):
    seed=7800000+100000*types.index(kind)+1000*confirm.cases.index(n)+rep
    rng=np.random.default_rng(seed)
    a=e.read(n);t=a['head'][:,0];tm=(t-t[0])/(t[-1]-t[0])
    fb=cams[n][0];K=a['K'];center=K[:2,2]
    amp=rng.uniform(.25,1.10)
    warp=rng.uniform(.5,2.)
    dur=rng.uniform(.25,.80);start=rng.uniform(.02,.98-dur)
    active=np.clip(np.minimum(tm-start,start+dur-tm)/.04,0.,1.)
    angle,phi=rng.uniform(-np.pi,np.pi,size=2)
    normal=np.array([np.cos(angle),np.sin(angle)])
    motion=np.array([np.cos(phi),np.sin(phi)])
    offset=rng.uniform(-.45,.45);axes=rng.uniform(.40,1.10,size=2)
    jitter=rng.uniform(.05,.20);remove=rng.uniform(.05,.2)
    rows=[];obs={}
    for j in range(0,len(t)-2,2):
        v=a['obs'].get(j,np.empty((0,7))).astype(float)
        v=v[rng.random(len(v))>remove]
        xy=(v[:,2:4]-center)/center
        idx=j+v[:,0].astype(int)
        v[:,4:6]+=sign*rng.normal(0.,jitter,size=(len(v),2))
        v[:,6]+=rng.normal(0.,.08,size=len(v))/fb
        if kind in ('depth','mixed'):
            phase=np.tanh((.50-tm[idx])/.10) if rep%2 else 1.
            v[:,6]+=sign*amp*phase*(1.+.35*xy[:,1])/fb
        if kind in ('half','moving','radial','mixed'):
            use=xy@normal>offset
            if kind in ('moving','mixed'):
                loc=normal[None,:]*(1.4*((tm[idx]-start)/dur-.5))[:,None]+offset*motion
                use=np.sum(((xy-loc)/axes)**2,axis=1)<1.
            direction=xy/np.maximum(np.linalg.norm(xy,axis=1)[:,None],.1) if kind=='radial' else motion
            v[:,4:6]+=sign*warp*(active[idx]*use*(v[:,1]-v[:,0]))[:,None]*direction
        v=v[v[:,6]>1.e-6]
        if j in a['obs']:obs[j]=v
        rows.append(v)
    a['obs']=obs
    ctrl,_,_=e.stream(a,'B0')
    D=dict(K=K,T=a['T'],stamps=a['stamps'],rates=a['rates'],t=t)
    z=estimates(n,D,rows)
    return a,ctrl,t[2::2],z,dict(route=n,kind=kind,rep=rep,sign=sign,seed=seed,amplitude=amp,flow=warp,jitter=jitter,drop=remove)
def run(n,kind,rep,sign):
    fn=dst/f'{n}_{kind}_{rep:03d}_{sign}.json'
    if fn.is_file():return
    st=time.time()
    a,ctrl,t,z,params=scenario(n,kind,rep,sign)
    base=e.score(a,ctrl)['ape'];rows=[]
    for rule in rules:
        p,s=capped(a,newcue(t,z,rule),'soft');r=e.score(a,p)
        if rep==0:
            from experiment_offset import independent
            count,value=independent(a,p)
            assert count==r['paired'] and abs(value-r['ape'])<1.e-8
        rows.append(dict(**params,method=rule,ape=r['ape'],along=r['along10'],across=r['across10'],effect=100*abs(s[:,-1]).mean(),base=base,pct=100*(r['ape']/base-1)))
    tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(fn)
    print(time.strftime('%H:%M:%S'),fn.stem,round(time.time()-st,2),[round(float(x['pct']),2) for x in rows],flush=True)
if __name__=='__main__':
    for rep in range(32):
        for kind in types:
            for n in confirm.cases:
                for s in (-1,1):
                    if (dst/'stop').exists():raise SystemExit()
                    run(n,kind,rep,s)
