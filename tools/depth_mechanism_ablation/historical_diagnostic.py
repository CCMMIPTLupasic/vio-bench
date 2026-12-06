"""Describe the already observed Terra gain; keep all new interventions frozen."""
import hashlib,json
from pathlib import Path
import numpy as np
from analyze import components,rmse
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205';O=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia'
loaded={};paths={}
for family in ('all','mono_raw','mono_stereo'):
 p=O/family/'full/gyro_online/heading/matched_position_eval.txt';loaded[family]=np.loadtxt(p,ndmin=2)[:,:7];paths[family]=p
support=set.intersection(*(set(np.round(a[:,0],6)) for a in loaded.values()));times=sorted(support);truth=None;rows={}
for family,a in loaded.items():
 lookup={t:i for i,t in enumerate(np.round(a[:,0],6))};a=a[[lookup[t] for t in times]]
 if truth is None:truth=a[:,4:7]
 np.testing.assert_allclose(a[:,4:7],truth,atol=1e-8,rtol=0)
 rows[family]=dict(APE_SE3_m=rmse(a[:,1:4],truth),**components(a[:,1:4],truth),source=str(paths[family].relative_to(R)),sha256=hashlib.sha256(paths[family].read_bytes()).hexdigest())
base,nn=rows['all'],rows['mono_raw'];delta=base['APE_SE3_m']**2-nn['APE_SE3_m']**2;xy=base['RMSE_reference_XY_m']**2-nn['RMSE_reference_XY_m']**2;z=base['RMSE_reference_Z_m']**2-nn['RMSE_reference_Z_m']**2
shape=base['APE_Sim3_diagnostic_m']**2-nn['APE_Sim3_diagnostic_m']**2
assert abs(delta-xy-z)<1e-10
result=dict(GT=len(times),runs=rows,SE3_MSE_reduction=delta,reference_XY_share_of_MSE_reduction=xy/delta,reference_Z_share_of_MSE_reduction=z/delta,difference_in_scale_removable_parts_share=1-shape/delta,remaining_difference_after_oracle_scale_MSE=shape,scope='Descriptive decomposition of completed seed0 controls, not causal allocation to neural mechanisms. Every main APE keeps scale1. ReferenceZ assumes planarGPS; no measured height or newinference.')
(D/'historical-diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
