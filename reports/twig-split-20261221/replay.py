from pathlib import Path
import csv,time,sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from native import velocity_window as vw
from adaptive import Adaptive,pair
from reference import publish,score,independent,validate
ROUTES=['m3ed','ponds','sand','city','summer','winter','rosario']
DEFAULT=['strict','fixed','rv','raw','r','v','lag','gate']
def save(name,rows):
    with open(name,'w') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)

def replay(a,solver=None):
    w=vw.VelocityWindow(a['stamps'],a['acc'],observer=True)
    w.enable_acceleration_gate(.005);w.require_motion=True
    w.gravity.advance=lambda p,*args:p
    rows=[]
    with patch.object(vw,'_pair',pair if solver else vw._pair),patch.object(vw,'_solve',solver or vw._solve):
        for i,(u,g) in enumerate(zip(a['poses'],a['gyro'])):
            j=(i-1)//2
            if i%2==1:w.stereo_cue=(0.,a['s'][j])
            C=a['cov'][j] if i else None
            if C is not None and np.isnan(C).all():C=None
            rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
    return np.array(rows)
def run(n,models=DEFAULT,configs=None,prefix=''):
    a=dict(np.load('data/'+n+'.npz'))
    ref=dict(np.load('data/'+n+'-eval.npz'))
    base=score(ref,ref['live'])
    rows=[]
    for mode in models:
        solver=None if mode=='strict' else Adaptive(**(configs[mode] if configs else dict(mode=mode)))
        start=time.perf_counter()
        q=replay(a,solver)
        p=publish(a,q)
        elapsed=time.perf_counter()-start
        if mode in ('strict','fixed'): print(n,mode,'deviation',validate(p,ref['live']),flush=True)
        s=score(ref,p);m,ape=independent(ref,p)
        assert s['paired']==m==base['paired'] and abs(ape-s['ape'])<1.e-6
        rec=np.array(solver.records) if solver else np.empty((0,12))
        blocks=rec[rec[:,2]==1]
        delta=100*(ape/base['ape']-1)
        np.savez_compressed('paths/'+n+'-'+mode+'.npz',p=p,records=rec)
        rows.append(dict(route=n,model=mode,**s,pct=delta,ms=elapsed*1000/len(q),
                 blocks=len(blocks),pred=blocks[:,9].sum(),nominal=blocks[:,10].sum(),components=6*blocks[:,1].sum()))
        print(n,mode,round(ape,6),round(delta,3),'%',round(elapsed,2),flush=True)
    save('paths/'+prefix+n+'.csv',rows)
    return rows
if __name__=='__main__':
    Path('paths').mkdir(exist_ok=True)
    if len(sys.argv)>1:run(sys.argv[1])
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            result=sum(pool.map(run,ROUTES),[])
        save('results.csv',result)
