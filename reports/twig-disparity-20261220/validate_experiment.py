from experiment_offset import *
def local_sequence(n,z):
    a=load(n);end=a['post'][2::2,0]
    obs=np.full((len(end),1+z.shape[1]-1),-99.)
    obs[:,0]=end
    k=np.searchsorted(end,z[:,0]-1.e-7)
    for i,ix in enumerate(k):
        if ix<len(end) and z[i,0]>end[0]-.24+1.e-7:
            assert not np.any(obs[ix,1:]>-90)
            obs[ix,1:]=z[i,1:]
    return obs
def evaluate_test(n):
    cfg=Settings(mode='soft');rows=[]
    a=load(n);seq=sequence(n)
    tests={'lowNoise':replace(cfg,noise=.25),'highNoise':replace(cfg,noise=.35),'shorter':replace(cfg,horizon=6),'longer':replace(cfg,horizon=14),'strong':replace(cfg,response=1./6),'weaker':replace(cfg,response=1./10),'veryStrong':replace(cfg,response=1./5)}
    if n=='m3ed':tests['rebuilt']=cfg
    if n!='city':tests['sparse']=cfg
    for tag,c in tests.items():
        z=seq
        if tag=='rebuilt':z=np.load('tree-rebuilt.npy')
        if tag=='sparse':z=local_sequence(n,np.load(n+'-single.npy'))
        trace=filter_trace(z,c);p=replay(a,trace);r=score(n,a,tag,p)
        np.savez_compressed(root/'runs'/(n+'-'+tag+'.npz'),p=p,trace=trace)
        print(n,tag,round(r['ape'],4),round(r['change'],2),flush=True)
        rows.append(r)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('check.csv',sum(pool.map(evaluate_test,runs),[]))
