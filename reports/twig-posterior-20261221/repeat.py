from posterior import *
from restart import stereo
from summary import read
def repeats(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    hist=[r for r in read('historical') if r['route']==n and r['model']=='unshrunk']
    opts=alternatives(a,g,t)
    rows=[]
    for seed in range(421,429):
        f=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')
        w=get_weights(t,f['z'])
        for name in ['previous','dynamic_mean','dynamic_full']:
            p=publish(a,window(a,t,w,*opts[name]))
            row=metrics(n,name,ref,p)
            if name=='previous':
                refold=next(v for v in hist if int(v['seed'])==seed)
                assert abs(float(refold['ape'])-row['ape'])<1.e-7
            if seed==421:validate(p,np.load('paths/'+n+'-'+name+'.npz')['p'])
            rows.append(dict(**row,seed=seed))
    print(n, 'seeds', np.round([np.mean([r['pct'] for r in rows if r['model']==m]) for m in ['previous','dynamic_mean','dynamic_full']],3),flush=True)
    return rows
def restart_trial(n):
    A,g,t,z=load(n);R=dict(np.load('data/'+n+'-eval.npz'))
    f=dict(np.load('fits/'+n+'-fit.npz'))
    np.testing.assert_allclose(f['t'][:len(g)],t[1:],rtol=0,atol=1.e-6)
    out=[]
    for frac in [0,.25,.5,.75]:
        j=int(len(g)*frac);k=2*j
        a=A.copy()
        for key in ('native','poses','gyro'):a[key]=A[key][k:]
        for key in ('log','cov'):a[key]=A[key][j:]
        start=t[j]
        ix=int(np.searchsorted(a['at'],start)) if j else 0
        for key in ('at','head'):a[key]=A[key][ix:]
        ref=dict(R,live=R['live'][ix:])
        a['s']=stereo(t[j+1:],{k:x[j:] for k,x in f.items()})
        if not j:np.testing.assert_allclose(A['s'],a['s'],atol=1.e-10)
        w=get_weights(t[j:],z[j:])
        opts=alternatives(a,g[j:],t[j:])
        for name in ['strict','previous','dynamic_mean','dynamic_full']:
            p=publish(a,window(a,t[j:],np.ones_like(w) if name=='strict' else w,*opts[name]))
            if not j:validate(p,np.load('paths/'+n+'-'+name+'.npz')['p'])
            h=score(ref,p);cnt,v2=independent(ref,p)
            assert h['paired']==cnt and abs(h['ape']-v2)<1.e-6
            if name=='strict':base=v2
            out.append(dict(route=n,model=name,fraction=frac,**h,pct=(v2/base-1)*100))
        print(n,frac,[round(float(o['pct']),2) for o in out[-4:]],flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        if '--restart-only' not in sys.argv:save('seeds.csv',sum(pool.map(repeats,ROUTES),[]))
        save('restart.csv',sum(pool.map(restart_trial,ROUTES),[]))
