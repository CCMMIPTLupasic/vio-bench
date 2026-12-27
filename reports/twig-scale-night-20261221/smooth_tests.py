from smooth import *
from perturb import jobs,out
from functools import lru_cache
import csv
@lru_cache(maxsize=4)
def clean(n):return load(n)
def run_perturb():
    rows=[]
    for n,rep,block,s in jobs(24):
        if not rep:continue
        f=out/f'{n}_{rep:03d}_{block}_{s}.npz'
        u=dict(np.load(f))
        ref=json.loads(str(u['results']))[0]
        a={**clean(n),**{k:u[k] for k in ('post','gyro','log','cov')}}
        q=terms(u['t'],u)
        for tag,(p,state) in models(a,q):
            r=e.score(a,p)
            rows.append(dict(**{k:ref[k] for k in ('route','rep','block','sign','px','noise','lost','seed')},method=tag,ape=r['ape'],base=ref['ape'],pct=100*(r['ape']/ref['ape']-1)))
        if len(rows)%112==0:print(time.strftime('%H:%M:%S'),len(rows)//4,flush=True)
    save('smooth-perturb.csv',rows)
if __name__=='__main__':run_perturb()
