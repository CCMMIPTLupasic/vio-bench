from trace_turn import *
from full_est import solve_part
def job(n):
    v,_=dataset(n)
    out=[]
    for f in [0,.25,.5,.75]:
        k=2*int(f*(len(v['base'])//2))
        modes={'open':('base','nogate'),'open_w':('softpoint','nogate'),'solo_b':('base','solo'),'solo_w':('softpoint','solo')}
        conf=[(m,RobustTurn(rate_correction=value(),mode=s))for m,(_,s) in modes.items()]
        var={m:v[key][k:]for m,(key,_) in modes.items()}
        rows=solve_part(n,f,conf,var,range(421,429)if not f else [421])
        print(n,f,[(m,round(np.mean([r['ape'] for r in rows if r['model']==m]),5))for m in modes],flush=True)
        out+=rows
    save('paths/'+n+'-factor.csv',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('factor.csv',sum(pool.map(job,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
