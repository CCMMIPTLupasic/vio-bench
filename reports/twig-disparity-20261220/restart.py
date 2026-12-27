from experiment_offset import *
def split(n):
    rows=[];a=load(n);s=sequence(n)
    for fraction in (.25,.5,.75):
        k=2*int(len(a['post'])*fraction/2)
        b=a.copy()
        for key in ('native','head','post','gyro','at','live'):b[key]=a[key][k:]
        for key in ('log','cov'):b[key]=a[key][k//2:]
        start=b['post'][0,0]
        warm=int(np.searchsorted(b['at'],start))
        b['at']=b['at'].copy();b['at'][:warm]=-np.inf
        ctrl=replay(b,filter_trace(s[k//2:],configs['observer']))
        view={**b,'live':b['live'][warm:]}
        base=e.score(view,ctrl[warm:])['ape']
        for tag in ('soft','strong'):
            cfg=configs['soft'] if tag=='soft' else Settings(mode='soft',response=1./6)
            trace=filter_trace(s[k//2:],cfg);pos=replay(b,trace)
            test=e.score(view,pos[warm:])['ape']
            assert abs(independent(view,pos[warm:])[1]-test)<1.e-8
            rows.append(dict(route=n,tag=tag,fraction=fraction,starts=start,baseline=base,ape=test,delta=100*(test/base-1)))
            print(n,fraction,tag,round(base,3),round(test,3),round(100*(test/base-1),2),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('restarts.csv',sum(pool.map(split,runs),[]))
