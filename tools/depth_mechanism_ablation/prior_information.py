"""Describe actual birth priors; diagonal scale sensitivity is not Schur information."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'


def build():
 result={}
 for path in (D/'gpu/jobs/terrasentia').glob('mono_both_s*/full/neural-birth-packet.npz'):
  a=np.load(path);rho=a['rho'].astype(float);weight=a['weight'].astype(float);nn=a['neural'].astype(bool);valid=(rho>0)&(weight>0)
  q={}
  for name,mask in [('native',valid&~nn),('neural',valid&nn)]:
   z=1/rho[mask];relative_sigma=1/np.sqrt(weight[mask])/rho[mask]
   information=weight*rho**2
   q[name]=dict(points=int(mask.sum()),coverage=float(mask.mean()),depth_m_quantiles=np.quantile(z,[.1,.5,.9]).tolist(),relative_sigma_quantiles=np.quantile(relative_sigma,[.1,.5,.9]).tolist(),sum_diagonal_logscale_curvature=float(information[mask].sum()),median_frame_diagonal_logscale_curvature=float(np.median(np.where(mask,information,0).sum(axis=1))))
  q['neural_fraction_of_total_nominal_diagonal_logscale_curvature']=q['neural']['sum_diagonal_logscale_curvature']/sum(q[k]['sum_diagonal_logscale_curvature'] for k in ('neural','native'))
  q['scope']='At birth predicted rho: w*(d rho/d logscale)^2=w*rho^2, only diagonal unrobustified prior contribution. Not marginalized graph information, not a causal share or empirical uncertainty; shared predictions correlated. Native target-depth factors excluded.'
  result[path.parts[-3]]=q
 (D/'prior-information.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(build(),indent=2))
