"""Global post-graph metric scale injection; no use of GT while estimating."""
from contrast import *
def injected(a,frac):
    b=a.copy()
    origin=a['native'][0,1:4].copy()
    for k in ('post','native','head'):
        b[k]=a[k].copy()
        b[k][:,1:4]=origin+(1.+frac)*(a[k][:,1:4]-origin)
    return b
def score_case(n):
    rows=[];a=load(n)
    for frac in [-.05,.05]:
        b=injected(a,frac)
        base=None
        for tag in ['observer','slow03','smooth3','smooth6wide']:
            p,t=predict(b,tests[tag]) if tag in tests else replay(b,configs[tag])
            assert np.array_equal(p[:,0],a['live'][:,0])
            r=evaluate(n,tag,p,a,t,perturbed=True)
            if tag=='observer':base=r
            q=np.load(here/'runs'/(n+'-'+tag+'.npz'))
            orig=q['p'][:,1:4]; center=orig-orig.mean(0)
            pos=p[:,1:4]; gain=np.sum((pos-pos.mean(0))*center)/np.sum(center**2)
            r['input_pct']=100.*frac
            r['response_pct']=100*(1-(gain-1.)/frac)
            r['ape_vs_perturbed_baseline_pct']=100*(r['ape']/base['ape']-1)
            r['avg_bias_change_pct']=100*np.mean(t[:,4]-q['trace'][:,4]) if len(t) else ''
            rows.append(r)
            np.savez_compressed(here/'stress'/(n+'-'+tag+str(int(frac*100))+'.npz'),p=p,trace=t)
            print(n,frac,tag,round(r['response_pct'],2),flush=True)
    save(here/'stress'/(n+'.csv'),rows)
    return rows
if __name__=='__main__':
    (here/'stress').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(pool.map(score_case,e.routes),[])
    save('injected.csv',rows)
