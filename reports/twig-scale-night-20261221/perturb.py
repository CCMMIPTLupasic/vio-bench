"""Paired CPU stress at the KLT point interface, keeping neural graph outputs fixed."""
import csv,os,time,traceback
from geometry import *
from consensus import *
cases=('m3ed','summer','winter','rosario')
blocks=('constant','ramp','burst','noise')
methods={'dual':Guard(),'paired':Guard(paired=True),'direct':Guard(response='raw')}
out=Path('perturb')
out.mkdir(exist_ok=True)
def disturb(n,rep,block,sign):
    seed=100000*blocks.index(block)+1000*cases.index(n)+rep
    rng=np.random.default_rng(seed)
    a=e.read(n);t=a['head'][:,0];tm=(t-t[0])/(t[-1]-t[0]);fb=cams[n][0]
    # Antithetic realizations share the track noise and differ only in the injected zero point.
    amplitude=.30+.60*rng.random() if rep else .60
    if block=='constant':shift=0*tm+1.
    elif block=='ramp':shift=1.-2.*tm
    elif block=='burst':
        begin=.05+.50*rng.random();width=.15+.20*rng.random()
        shift=np.clip((np.minimum(tm-begin,begin+width-tm))/.025,0.,1.)
    else:shift=tm*0.
    shift*=amplitude*sign
    noise=.05+.20*rng.random() if rep else 0.
    missing=rng.uniform(0.,.40) if rep else 0.
    rows=[];obs={};times=[]
    for j in range(0,len(t)-2,2):
        v=a['obs'].get(j,np.empty((0,7))).astype(float)
        if missing:
            v=v[rng.random(len(v))>missing]
            v[:,4:6]+=rng.normal(0.,noise,size=(len(v),2))
            v[:,6]+=rng.normal(0.,noise*.5,len(v))/fb
        v[:,6]+=shift[j+v[:,0].astype(int)]/fb
        v=v[v[:,6]>1.e-6]
        if j in a['obs']:obs[j]=v
        rows.append(v)
        times.append(t[j+2])
    a['obs']=obs
    ctrl,_,_=e.stream(a,'B0')
    if not rep and not sign:e.validate(ctrl,a['live'])
    D=dict(K=a['K'],T=a['T'],stamps=a['stamps'],rates=a['rates'],t=t)
    fits=dict(t=np.array(times))
    for key,px in [('all',0.),('pixel6',6.)]:
        fits[key]=estimate(n,D,rows,dict(parallax=px))
    return a,ctrl,fits,dict(route=n,rep=rep,block=block,sign=sign,px=amplitude*sign,noise=noise,lost=missing,seed=seed)
def once(n,rep,block,sign):
    start=time.time()
    path=out/f'{n}_{rep:03d}_{block}_{sign}.npz'
    if path.exists():return
    a,ctrl,f,meta=disturb(n,rep,block,sign)
    results=[];base=e.score(a,ctrl)
    for tag in ['base',*methods]:
        if tag=='base':v=ctrl;effect=0.
        else:
            z=dual(f['t'],f,methods[tag]);v=replay(a,z)
            effect=100*np.mean(np.abs(z[:,2]))
        r=e.score(a,v)
        results.append(dict(**meta,method=tag,ape=float(r['ape']),along=float(r['along10']),across=float(r['across10']),effect=float(effect),pct=float(100*(r['ape']/base['ape']-1))))
    import json
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as h:
        np.savez_compressed(h,**f,post=a['post'],gyro=a['gyro'],cov=a['cov'],log=a['log'],results=json.dumps(results))
    tmp.replace(path)
    print(time.strftime('%H:%M:%S'),path.stem,round(time.time()-start,1),[round(x['ape'],3) for x in results],flush=True)

def jobs(count):
    for rep in range(count+1):
        for block in blocks:
            for n in cases:
                for s in ((0,) if block=='noise' else (1,-1)):
                    yield n,rep,block,s
if __name__=='__main__':
    count=int(sys.argv[1])
    for args in jobs(count):
        if (out/'stop').exists():break
        once(*args)
