from pathlib import Path
import numpy as np
import json
d=Path(__file__).parent
x=np.genfromtxt(d/'stress.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
out={}
rng=np.random.default_rng(20261215)
for kind in ['clean','transient','drift','persistent','coherent']:
 y=x[x['kind']==kind]
 masks={'all':np.ones(len(y),bool)}
 if kind!='clean':masks.update(high=(y['px']>=10)&(y['fraction']>=.25))
 for typ,subset in masks.items():
  g=y[subset]
  a=g[g['pnp']==1]
  assert all(np.isfinite(a[k]).all() for k in ('student','spread','groups','full'))
  modes=['l2','student','ct3','groups','spread','full']
  data=dict(n=len(g),failed=len(g)-len(a),median_mm={k:float(np.median(a[k])*1000) for k in modes},
            mean_mm={k:float(np.mean(a[k])*1000) for k in modes},
            p95_mm={k:float(np.percentile(a[k],95)*1000) for k in modes})
  cells=[]
  for ds in np.unique(a['ds']):
   z=a[a['ds']==ds]
   # Aggregate repeated corruption settings per source interval before resampling.
   vals=[]
   for start in np.unique(z['k']):
    block=z[z['k']==start]
    vals.append([np.mean(block[k])*1000 for k in modes])
   cells.append(np.asarray(vals))
  avg=np.stack([m.mean(0) for m in cells]).mean(0)
  boot=np.stack([m[rng.integers(len(m),size=(5000,len(m)))].mean(1) for m in cells]).mean(0)
  data['equal_record_means_mm']=dict(zip(modes,avg))
  data['contrasts_mm']={}
  for k,j in [(4,1),(5,3),(5,1)]:
   data['contrasts_mm'][modes[k]+' minus '+modes[j]]=dict(mean=avg[k]-avg[j],bootstrap95=np.percentile(boot[:,k]-boot[:,j],[2.5,97.5]).tolist())
  out[kind+'_'+typ]=data
  print(kind,typ, data['failed'],np.round(avg,2),np.round(np.percentile(boot[:,5]-boot[:,3],[2.5,97.5]),3))
(d/'cpu.json').write_text(json.dumps(out,indent=2))
