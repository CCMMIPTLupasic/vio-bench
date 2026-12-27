"""Recompute the course, gravity, optical estimates, posterior and final poses."""
from trajectory import *
from model import Model
from geometry import packet_features, FB
from restart import stereo
from sensitivity import bank
from reference import score,independent
from summary import read
def solve_part(n,frac,configs,variants=None,seeds=(421,)):
    A,g,t,z=load(n);R=dict(np.load('inputs/'+n+'-ref.npz'))
    f=dict(np.load('fits/'+n+'-fit.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    j=int(frac*len(g));k=2*j;ix=int(np.searchsorted(A['at'],t[j])) if j else 0
    a=A.copy();ref=R.copy()
    for label in ('pre','native','gyro'):ref[label]=R[label][k:]
    for label in ('native','poses','gyro'):a[label]=A[label][k:]
    for label in ('log','cov'):a[label]=A[label][j:]
    for label in ('at','head'):a[label]=A[label][ix:]
    ref['live']=R['live'][ix:]
    a['s']=stereo(t[j+1:],{l:x[j:] for l,x in f.items()})
    if not j:np.testing.assert_allclose(a['s'],A['s'],atol=1.e-10)
    r=t[j:]
    truth=dict(np.load('inputs/'+n+'-auto.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base'][k:]
    groups=np.split(o['rows'],o['cut'][:-1])[j:]
    hist=[v for v in read('old_rates') if v['route']==n and v['model']=='auto']
    rows=[];data={}
    for tag,turn in configs:
        us,trace=poses(ref,inc if variants is None else variants[tag],turn)
        h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(r)-1)])
        inp=dict(a,poses=us)
        est=np.clip(bank(inp,h,r)[0][:,-2],-.2,.2)
        if not j and tag=='base':
            np.testing.assert_allclose(h,g,atol=1.e-7)
            np.testing.assert_allclose(est,truth['target'],atol=1.e-7)
        data[tag+'_angle']=np.rad2deg(trace);data[tag+'_target']=est
        for seed in seeds:
            signal=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')['z'][j:]
            w=get_weights(r,signal)
            path=run(inp,r,est,w)
            if seed==421:data[tag]=path
            m=score(ref,path);cnt,v=independent(ref,path)
            assert cnt==m['paired'] and abs(v-m['ape'])<1.e-6
            if tag=='base' and not j:
                if seed==421:validate(path,truth['p'])
                assert abs(v-float(next(x['ape'] for x in hist if int(x['seed'])==seed)))<1.e-6
            rows.append(dict(route=n,model=tag,start=frac,seed=seed,**m))
    if not j and variants is None and configs[0][0]=='direct':np.savez_compressed('result/'+n+'-est.npz',**data)
    return rows
from state import read_obs,estimate
from adaptive_turn import AdaptiveTurn
def configs(o):
    x=estimate(o)
    y=estimate(o,tau=1.)
    old=np.nan_to_num(o['old'])
    return [('direct',AdaptiveTurn(x[:,1],x[:,0]-old)),
            ('gated',AdaptiveTurn(x[:,1],x[:,0]-old,True)),
            ('smooth',AdaptiveTurn(y[:,1],y[:,0]-old,True))]
def task(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        obs=read_obs(n)
        k=2*int(f*(len(obs['dt'])//2))
        conf=configs(read_obs(n,k))
        r=solve_part(n,f,conf,seeds=range(421,429) if not f else [421]);rows+=r
        print(n,f,np.round([np.mean([v['ape'] for v in r if v['model']==m]) for m,_ in conf],5),flush=True)
    save('result/'+n+'-estimated.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('estimated.csv',sum(pool.map(task,['sand','ponds','summer','city','m3ed','winter','rosario']),[]))
