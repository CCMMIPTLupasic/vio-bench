from posterior import *
from sensitivity import bank
from restart import stereo
from summary import read
def trial(n):
    A,g,t,z=load(n);R=dict(np.load('data/'+n+'-eval.npz'))
    f=dict(np.load('fits/'+n+'-fit.npz'))
    out=[];starts=[]
    archive=[r for r in read('restart') if r['route']==n and r['model']=='strict']
    for frac in [0,.25,.5,.75]:
        j=int(len(g)*frac);k=2*j
        a=A.copy()
        for key in ('native','poses','gyro'):a[key]=A[key][k:]
        for key in ('log','cov'):a[key]=A[key][j:]
        ix=int(np.searchsorted(a['at'],t[j])) if j else 0
        for key in ('at','head'):a[key]=A[key][ix:]
        ref=dict(R,live=R['live'][ix:])
        a['s']=stereo(t[j+1:],{k:x[j:] for k,x in f.items()})
        base=next(float(r['ape']) for r in archive if float(r['fraction'])==frac)
        traj,log=bank(a,g[j:],t[j:],rates=(0.,.0025,.005,.01,.02,.04,.08))
        narrow,_=bank(a,g[j:],t[j:])
        if not j:np.savez_compressed('paths/'+n+'-extended.npz',traj=traj,log=log)
        for tag,S in [('auto',narrow),('wide',traj)]:
            v=np.clip(S[:,-2],-.2,.2)
            for seed in range(421,422 if j else 429):
                fz=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')['z']
                w=get_weights(t[j:],fz[j:])
                p=run(a,t[j:],v,w)
                h=score(ref,p);cnt,v2=independent(ref,p)
                assert h['paired']==cnt and abs(h['ape']-v2)<1.e-6
                if seed==421:
                    starts.append(dict(route=n,model=tag,fraction=frac,**h,pct=(v2/base-1)*100))
                if not j:
                    out.append(dict(**metrics(n,tag,ref,p),seed=seed))
                    if seed==421:np.savez_compressed('paths/'+n+'-'+tag+'.npz',p=p,target=v)
    print(n,[(k,round(float(np.mean([r['pct'] for r in out if r['model']==k])),3)) for k in ['auto','wide']],flush=True)
    return out,starts
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(trial,ROUTES))
    save('rates.csv',sum(a,[]));save('rate_restart.csv',sum(b,[]))
