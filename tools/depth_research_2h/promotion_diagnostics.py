"""Test the data-availability premise before changing another late-depth gate."""
import json
from pathlib import Path
import numpy as np
from promotion_proxy import reference
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
p=np.load(D/'promotion-export/method-input.npz');g=np.load(D/'promotion-export/evaluation-only.npz')
limit=json.loads((R/'results/depth-research-5h-20261204/gpu/jobs/m3ed/all/case.json').read_text())['zmax'];rows=[];ratios={'birth_valid':[],'birth_missing':[]};source_ratios=[]
for count in (171,201,301,501,751,901,971,1025):
 key=f'w{count}_';q=p[key+'query'];birth=q[:,0].astype(int);valid=p[key+'valid_query'];missing=valid&((p[key+'source_rho']<=0)|(p[key+'source_precision']<=0));availability=p[key+'visible']&(p[key+'target_rho']>0)&(p[key+'target_precision']>0)&(np.arange(12)[:,None]>birth[None,:]);support=availability.sum(0)
 strict=np.array([len(js)>=3 and np.ptp(js)>=4 for js in (np.flatnonzero(availability[:,i]) for i in range(len(q)))])
 truth=reference(p,g,count,details=True);z=np.array([v['source_Z'] for pid,v in truth.items() if missing[pid]])
 for pid,v in truth.items():
  category='birth_missing' if missing[pid] else 'birth_valid'
  if not missing[pid] and p[key+'source_rho'][pid]>0:source_ratios.append(1/p[key+'source_rho'][pid]/v['source_Z'])
  for j,depth in zip(v['frames'],v['target_Z']):
   if j>birth[pid] and availability[j,pid]:ratios[category].append(1/p[key+'target_rho'][j,pid]/depth)
 rows.append(dict(window=count,missing=int(missing.sum()),eligible_span4=int((missing&(birth<=6)).sum()),later_any=int((missing&(support>=1)).sum()),later_at_least3=int((missing&(support>=3)).sum()),later_three_span4=int((missing&strict).sum()),GT_valid_missing=len(z),GT_missing_source_Z_median=float(np.median(z)) if len(z) else None,GT_missing_beyond_configured_range=int((z>limit).sum())))
moving=[r for r in rows if r['GT_valid_missing']>0];totals={key:sum(r[key] for r in moving) for key in ('missing','eligible_span4','later_any','later_three_span4','GT_valid_missing','GT_missing_beyond_configured_range')}
depth={}
for category,values in ratios.items():
 a=np.asarray(values);depth[category]=dict(observations=len(a),median_ratio=float(np.median(a)),median_abs_relative_error=float(np.median(np.abs(a-1))),ratio_p10_p90=np.percentile(a,[10,90]).tolist())
result=dict(premise='Most missing-birth points will acquire enough reliable metric target depth within the current tracker window',windows=rows,moving_window_totals=totals,configured_range_max_m=limit,target_depth_by_birth_status=depth,source_born_median_ratio=float(np.median(source_ratios)),scope='Exploratory selected fixed-window availability/GT depth diagnostics; not whole-route counts or graph-factor-weighted causality. GT only in evaluation packet.')
(D/'promotion-premise.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
