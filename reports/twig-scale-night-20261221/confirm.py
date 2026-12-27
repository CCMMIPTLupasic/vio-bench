"""Fresh sensor-perturbation panel. Full post-graph replay on four stereo records."""
from extended import *
from altered_imu import residuals
from pathlib import Path
import traceback
cases=('m3ed','summer','winter','rosario')
types=('uniform','yaw','cluster','gyro','sync','mixed')
dst=Path('confirm');dst.mkdir(exist_ok=True)
def distort(n,typ,rep,sign):
    seed=1000000+100000*types.index(typ)+1000*cases.index(n)+rep
    rng=np.random.default_rng(seed)
    a=e.read(n);t=a['head'][:,0];tm=(t-t[0])/(t[-1]-t[0]);fb=cams[n][0]
    b=a.copy()
    amp=rng.uniform(.25,1.10)
    warp=rng.uniform(.3,1.8)
    dur=rng.uniform(.2,.7);start=rng.uniform(0.,1.-dur)
    env=np.clip(np.minimum(tm-start,start+dur-tm)/.03,0.,1.)
    drift=rng.uniform(.02,.12);dt=rng.uniform(.001,.010)
    if typ in ('gyro','mixed'):
        axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
        u=np.array(b['stamps'])
        ramp=np.clip((u-t[0])/(t[-1]-t[0]),0.,1.)
        b['rates']=a['rates']+sign*np.deg2rad(drift)*ramp[:,None]*axis
        b['rates']+=rng.normal(0.,np.deg2rad(.1),size=b['rates'].shape)
        b['acc']=a['acc']+rng.normal(0.,.04,size=a['acc'].shape)
    if typ in ('sync','mixed'):b['stamps']=a['stamps']+dt*sign
    amb=residuals(a,b) if typ in ('gyro','mixed','sync') else 0
    K=a['K'];fx=K[0,0];cx=K[0,2];cy=K[1,2]
    region=rng.uniform(.1,.55);slope=rng.uniform(-.3,.3);corner=rng.choice([-1,1])
    rows=[];obs={};times=[]
    for j in range(0,len(t)-2,2):
        v=a['obs'].get(j,np.empty((0,7))).astype(float)
        idx=j+v[:,0].astype(int)
        x=(v[:,2]-cx)/fx;y=(v[:,3]-cy)/fx
        if typ=='uniform':v[:,6]+=sign*amp/fb
        if typ in ('yaw','mixed'):v[:,6]+=sign*amp*(1.+x*x)*env[idx]/fb
        if typ in ('cluster','mixed'):
            affected=(x*corner+slope*y>region-.3)
            shift=sign*warp*env[idx]*affected*(v[:,1]-v[:,0])
            v[:,4]+=shift;v[:,5]+=slope*shift
        if typ in ('mixed','uniform'):
            v=v[rng.random(len(v))>.15]
            v[:,4:6]+=rng.normal(0.,.15,size=(len(v),2))
        v=v[v[:,6]>1.e-6]
        if j in a['obs']:obs[j]=v
        rows.append(v);times.append(t[j+2])
    b['obs']=obs
    ctrl,_,_=e.stream(b,'B0')
    D=dict(K=b['K'],T=b['T'],stamps=b['stamps'],rates=b['rates'],t=t)
    fits=dict(t=np.array(times))
    for key,px in [('all',0.),('pixel6',6.)]:fits[key]=estimate(n,D,rows,dict(parallax=px))
    return b,ctrl,fits,dict(route=n,rep=rep,kind=typ,sign=sign,px=amp,noise_px=warp,seed=seed,amb=amb,start=start,dur=dur,dt=dt,drift_dps=drift)
def one(n,typ,rep,sign):
    fn=dst/f'{n}_{typ}_{rep:03d}_{sign}.json'
    if fn.is_file():return
    start=time.time()
    b,ctrl,f,meta=distort(n,typ,rep,sign)
    results=[];base=e.score(b,ctrl)
    for tag in ('base','soft10','soft20','guard20'):
        if tag=='base':v=ctrl;effect=0.
        else:
            cap=.10 if tag=='soft10' else .20
            v,s=replay_limit(b,f,cap,'guard' if tag=='guard20' else 'soft')
            effect=100*np.mean(np.abs(s[:,-1]))
        r=e.score(b,v)
        if rep==0:
            from experiment_offset import independent
            count,value=independent(b,v)
            assert count==r['paired'] and abs(value-r['ape'])<1.e-8
        results.append(dict(**meta,method=tag,ape=float(r['ape']),along=float(r['along10']),across=float(r['across10']),effect=float(effect),pct=float(100*(r['ape']/base['ape']-1))))
    tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(results,allow_nan=False));tmp.replace(fn)
    print(time.strftime('%H:%M:%S'),fn.stem,round(time.time()-start,1),[round(x['ape'],3) for x in results],flush=True)
if __name__=='__main__':
    for rep in range(32):
        for kind in types:
            for n in cases:
                for s in (-1,1):
                    if (dst/'stop').exists():raise SystemExit()
                    try:one(n,kind,rep,s)
                    except Exception:
                        traceback.print_exc()
                        raise
