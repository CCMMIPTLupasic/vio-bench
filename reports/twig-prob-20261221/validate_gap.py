from trace_turn import *
from full_est import solve_part
from compare import results
def inputs(n):
    v,_=dataset(n)
    x=np.load('gaps/'+n+'-obs.npz')['fill_w']
    new=np.where(v['ok_base'][:,None],v['base'],x)
    return dict(rescue=new,weighted=x,relaxed=x,gyro_gap=np.load('gaps/'+n+'-obs.npz')['fill_g'])
def test(n):
    variants=inputs(n)
    rows=[]
    for f in [0,.25,.5,.75]:
        k=2*int(f*(len(variants['rescue'])//2))
        conf=[(m,RobustTurn(rate_correction=value(),mode='nogate' if m=='relaxed' else 'normal'))for m in variants]
        r=solve_part(n,f,conf,{m:x[k:] for m,x in variants.items()},range(421,429)if not f else [421])
        print(n,f,np.round([np.mean([s['ape']for s in r if s['model']==m])for m in variants],6),flush=True)
        rows+=r
    save('paths_gap/'+n+'-full.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:out=sum(pool.map(test,['sand','ponds','city','m3ed','summer','winter','rosario']),[])
    save('validation.csv',out)
    results(out)
