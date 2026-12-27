"""Estimate only the rate-dependent correction, marginalizing the constant offset."""
from trials import *
def correction(o,c,tag):
    w=o['omega']
    if tag=='constant':k=np.full(len(w),c['k'])
    else:
        d=estimate(o,c,'independent' if tag=='independent_gain' else 'joint')
        k=d[:,3]
        if tag=='predict':k=np.r_[c['k'],np.where(np.isfinite(k),k,c['k'])[:-1]]
    return k*w
def config(n,f,tags):
    o,raw,c=data(n,f)
    out=[]
    for m in tags:
        if m=='standard':turn=RobustTurn(rate_correction=value())
        elif m=='joint':
            turn=YawTurn(estimate(o,c)[:,0],raw)
        else:
            turn=YawTurn(correction(o,c,m),raw,True)
        out.append((m,turn))
    return out
def one(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        tags=['constant','gain','joint','predict']
        r=solve_part(n,f,config(n,f,tags),seeds=range(421,429)if not f else [421])
        print(n,f,np.round([np.mean([s['ape']for s in r if s['model']==m])for m in tags],5),flush=True)
        rows+=r
    save('runs/'+n+'_all.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('main.csv',sum(pool.map(one,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
