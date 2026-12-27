"""Frozen input sensitivity. Same final pixels, two different revision histories."""
from pathlib import Path
import sys
import numpy as np
import cv2
import csv
from concurrent.futures import ProcessPoolExecutor
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent.parent/'usage'))
from local_probe import CASES, Pair, damage, estimate, fit_groups, initial_pose, metric_points, read_case, sensor_displacement, spread, write_csv
from stabilized import refine

def batch(v):
    cv2.setNumThreads(1)
    K=v['K']
    n=len(v['rho'])
    rows=[]
    for seed in range(16):
        rng=np.random.default_rng([20261215,seed,CASES.index(v['ds']),v['k']])
        order=rng.permutation(n)
        theta=rng.uniform(-np.pi,np.pi,n)
        dirs=np.column_stack([np.cos(theta),np.sin(theta)])
        for px in (0,1,3,5,10,20):
            if px==0 and seed:continue
            tr=[damage(v['xy'][:,order],dirs,round(.25*n),px,k)[:,np.argsort(order)] for k in ('transient','persistent')]
            np.testing.assert_array_equal(tr[0][-1],tr[1][-1])
            uv=tr[0][-1]
            pair=Pair(v['source'],uv,v['rho'],v['P'],np.empty((0,3)),np.empty(0),1.)
            start,ok=initial_pose(pair,K)
            row=dict(ds=v['ds'],k=v['k'],seed=seed,px=px,ok=int(ok),unit='',transient='',persistent='')
            rows.append(row)
            if not ok:continue
            X=metric_points(pair,K)
            w,_,split=fit_groups(pair,K,*v['shape'])
            if not split:w=np.ones(n)
            c=[spread(u,v['visible']) for u in tr]
            I=np.zeros_like(c[0])
            T=estimate(X,uv,K,start,I,w,True)
            for name,S in zip(('unit','transient','persistent'),[I]+c):
                pose=refine(X,uv,K,T,S,w)
                row[name]=1000*abs(sensor_displacement(pose[:3,:3],pose[:3,3],v['lever'])-v['truth'])
    return rows

def analyze():
    allrows=list(csv.DictReader((d/'stress_grid.csv').open()))
    rng=np.random.default_rng(20261216)
    records=[]
    for px in [0,1,3,5,10,20]:
        raw=[r for r in allrows if int(r['px'])==px]
        values=[]
        boot=[]
        for ds in CASES:
            samples=[r for r in raw if r['ds']==ds and int(r['ok'])]
            x=[]
            for key in sorted({r['k'] for r in samples}):
                x.append(np.mean([[float(r[k]) for k in ('unit','transient','persistent')] for r in samples if r['k']==key],axis=0))
            x=np.stack(x)
            values.append(x.mean(0))
            boot.append(x[rng.integers(len(x),size=(4000,len(x)))].mean(axis=1))
        v=np.mean(values,axis=0)
        b=np.mean(boot,axis=0)
        r=dict(px=px,attempted=len(raw),ok=sum(int(r['ok']) for r in raw),unit_mm=v[0])
        for j,k in enumerate(['transient','persistent'],1):
            r[k+'_mm']=v[j]
            r[k+'_gain_mm']=v[0]-v[j]
            r[k+'_lo'],r[k+'_hi']=np.percentile(b[:,0]-b[:,j],[2.5,97.5])
        records.append(r)
        print(px,*[round(x,3) for x in list(r.values())[3:]])
    write_csv(d/'stress_result.csv',records)
if __name__=='__main__':
    if '--simulate' in sys.argv:
        inputs=[]
        for ds in CASES:
            cases,_,_=read_case(d.parents[3]/'vio-gpu-session-20261211',d.parent.parent/'revisions.zip',ds)
            inputs.extend(cases)
        assert len(inputs)==153
        with ProcessPoolExecutor(max_workers=4) as pool:
            result=[r for sample in pool.map(batch,inputs) for r in sample]
        write_csv(d/'stress_grid.csv',result)
    analyze()
