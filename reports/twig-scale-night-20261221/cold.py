"""Reset only downstream history on nested, partially overlapping suffixes."""
from extended import *
from experiment_offset import independent
def cuts(n):
    rows=[];a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    for frac in (.10,.20,.25,.30,.40,.50,.60,.70,.75,.80):
        k=2*int(len(a['post'])*frac/2)
        b=a.copy()
        for key in ('native','head','post','gyro','at','live'):b[key]=a[key][k:]
        for key in ('log','cov'):b[key]=a[key][k//2:]
        start=b['post'][0,0]
        warm=int(np.searchsorted(b['at'],start))
        b['at']=b['at'].copy();b['at'][:warm]=-np.inf
        ctrl=e.window(b,'B0')
        view={**b,'live':b['live'][warm:]}
        base=e.score(view,ctrl[warm:])['ape']
        g={k1:v[k//2:] for k1,v in f.items()}
        for cap in (.1,.2):
            pos,s=replay_limit(b,g,cap,'soft')
            test=e.score(view,pos[warm:])['ape']
            assert abs(independent(view,pos[warm:])[1]-test)<1e-8
            rows.append(dict(route=n,cap=cap,fraction=frac,starts=start,baseline=base,ape=test,delta=100*(test/base-1)))
        print(n,frac,round(base,3),round(test,3),round(100*(test/base-1),2),flush=True)
    save('cold-'+n+'.csv',rows)
if __name__=='__main__':
    for n in sys.argv[1:] or routes:cuts(n)
