"""Exploratory controls added after looking at C3. Preserve missing-data fallback."""
import experiment as e
import numpy as np
from unittest.mock import patch
import csv
settings={'S1':.015,'S2':.06,'S3':.12}
def run(n):
    a=e.read(n)
    if n in e.routes[:6]:
        p,_,_=e.stream(a,'B0')
        e.validate(p,a['live'])
    rows=[]
    for tag,std in settings.items():
        def fixed(C,gain):
            if C is None:return e.prior(C,gain)
            return np.diag([13e-6]*3+[std**2])
        with patch.object(e.vw,'_prior',fixed):
            p=e.window(a,tag)
        rows.append(dict(route=n,tag=tag,sigma=std,**e.score(a,p)))
        np.save(e.out/(n+'-'+tag+'.npy'),p)
    print(n,flush=True)
    return rows
if __name__=='__main__':
    with e.ProcessPoolExecutor(max_workers=3) as pool:
        results=sum(pool.map(run,e.routes),[])
    with open('sensitivity.csv','w') as f:
        w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
