"""Exploratory 2x2 test of varying angular and length uncertainty."""
import experiment as e
import numpy as np
from unittest.mock import patch
import csv
def run(n):
    a=e.read(n)
    if n in e.routes[:6]:
        p,_,_=e.stream(a,'B0')
        e.validate(p,a['live'])
    rows=[]
    for tag in ['Frot','Flen']:
        def mixed(C,gain):
            P=e.control(C,gain,'C2')
            if C is not None:
                if tag=='Frot':P[:3,:3]=np.eye(3)*13e-6
                else:P[3,3]=.03**2
            return P
        with patch.object(e.vw,'_prior',mixed):
            p=e.window(a,tag)
        rows.append(dict(route=n,tag=tag,**e.score(a,p)))
        np.save(e.out/(n+'-'+tag+'.npy'),p)
    print(n,flush=True)
    return rows
if __name__=='__main__':
    with e.ProcessPoolExecutor(max_workers=3) as pool:
        results=sum(pool.map(run,e.routes),[])
    with open('isolate.csv','w') as f:
        w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
