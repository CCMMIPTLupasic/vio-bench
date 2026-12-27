"""Recompute the same perturbed Observer states with inertial support."""
from hybrid import *
from perturb import jobs,out
from functools import lru_cache
import json
@lru_cache(maxsize=4)
def clean(n):return load(n)
dst=Path('hybrid-stress');dst.mkdir(exist_ok=True)
def evaluate_one(f):
    record=dst/(f.stem+'.json')
    if record.exists():return
    u=dict(np.load(f))
    rows=json.loads(str(u['results']))
    ref=rows[0];n=ref['route'];a={**clean(n),**{k:u[k] for k in ('post','gyro','log','cov')}}
    z=evidence(u)
    for mode in ('soft','guide','sum','confirm'):
        p,s=calc(a,z,mode)
        r=e.score(a,p)
        rows.append(dict(**{k:ref[k] for k in ('route','rep','block','sign','px','noise','lost','seed')},method=mode,ape=float(r['ape']),along=float(r['along10']),across=float(r['across10']),effect=float(np.mean(abs(s[:,-1]))*100),pct=100*(float(r['ape'])/ref['ape']-1)))
    tmp=record.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(record)
    print(time.strftime('%H:%M:%S'),record.stem,*[round(x['ape'],3) for x in rows],flush=True)
if __name__=='__main__':
    for n,rep,block,s in jobs(24):
        f=out/f'{n}_{rep:03d}_{block}_{s}.npz'
        if not f.exists():break
        evaluate_one(f)
