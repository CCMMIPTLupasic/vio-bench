"""Perturb only observations of the scale estimator, keeping all other modules fixed."""
from memory import keep
from extended import *
from pathlib import Path
import traceback
dest=Path('diversity');dest.mkdir(exist_ok=True)
types=('region','random','flow','outage','stale')
def change(n,typ,rep,D,obs):
    seed=2500000+100000*types.index(typ)+1000*routes.index(n)+rep
    rng=np.random.default_rng(seed)
    K=D['K'];fb=cams[n][0];t=D['t'][2::2];tau=(t-t[0])/(t[-1]-t[0])
    x,y=K[:2,2]
    dur=rng.uniform(.05,.35);start=rng.uniform(.17,.95-dur)
    err=(-1 if rep%2 else 1)*rng.uniform(.30,.9)
    frac=rng.uniform(.65,.9)
    mask=rng.random((int((t[-1]-t[0])/3)+1,16)).argsort(axis=1)>=4
    speed=rng.uniform(.3,1.8)*(-1 if rep%2 else 1)
    preserve=[]
    for i,raw in enumerate(obs):
        a=raw.copy()
        if typ=='random':a=a[rng.random(len(a))<frac]
        if typ in ('region','flow'):
            ix=np.clip((a[:,2:4]*[2/x,2/y]).astype(int),0,3)
            ok=mask[int((t[i]-t[0])/3),ix[:,0]+4*ix[:,1]]
            if typ=='region':a=a[ok]
            else:
                a[~ok,4]+=speed*(a[~ok,1]-a[~ok,0])
                a[:,4:6]+=rng.normal(0.,.20,size=(len(a),2))
        if typ in ('stale','outage') and start<=tau[i]<start+dur:
            a=a[a[:,0]<a[:,1]]
        if typ=='stale' and start-.15<=tau[i]<start:
            a[:,6]+=err/fb
            a=a[a[:,6]>1.e-6]
        preserve.append(a)
    return preserve,dict(seed=seed,start=start,dur=dur,px=err,speed=speed,retain=frac)
def run(n,typ,rep):
    path=dest/f'{typ}-{n}-{rep:03d}.json'
    if path.exists():return
    st=time.time()
    a=load(n);D,obs=read(n)
    v,params=change(n,typ,rep,D,obs)
    t=D['t'][2::2]
    f=dict(all=estimate(n,D,v,{}),pixel6=estimate(n,D,v,dict(parallax=6.)))
    base=e.score(a,a['live'])['ape']
    rows=[]
    for tag in ('base','retain0.05'):
        u,w=(keep(t,f[k],tag,None) for k in ('all','pixel6'))
        z=np.c_[t,np.where(u*w>0,np.sign(u)*np.minimum(abs(u),abs(w)),0.)]
        p,s=capped(a,z,'soft')
        r=e.score(a,p)
        rows.append(dict(route=n,kind=typ,rep=rep,**params,method=tag,ape=r['ape'],along=r['along10'],across=r['across10'],effect=100*np.abs(s[:,-1]).mean(),pct=100*(r['ape']/base-1)))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(path)
    print(time.strftime('%H:%M:%S'),path.stem,round(time.time()-st,2),[round(x['ape'],4) for x in rows],flush=True)
if __name__=='__main__':
    for rep in range(48):
        for kind in types:
            for n in routes:
                if (dest/'stop').exists():raise SystemExit()
                run(n,kind,rep)
