"""Depth-reference evaluation after inference; all numbers derived from artifacts."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
def evaluate():
 base=D/'gpu';reference=base/'depth_reference/observations.npz'
 if not reference.exists():return None
 z=np.load(reference);gt=z['GT_Z'];common=z['stereo_valid'];point=z['point'];window=z['window']
 def stats(ratio,mask):
  eligible=int(mask.sum())
  mask=mask&np.isfinite(ratio)&(ratio>0)
  p=np.array([np.median(ratio[mask&(point==pid)]) for pid in np.unique(point[mask])])
  x=ratio[mask]
  return dict(observations=len(x),eligible_observations=eligible,valid_fraction=len(x)/eligible,points=len(p),observation_median_ratio=float(np.median(x)),point_median_ratio=float(np.median(p)),observation_median_abs_rel=float(np.median(np.abs(x-1))),point_median_abs_rel=float(np.median(np.abs(p-1))),observation_ratio_p10_p90=np.percentile(x,[10,90]).tolist())
 ratios={'SGBM_raw':z['stereo_raw_Z']/gt,'SGBM_plus1p5':z['stereo_corrected_Z']/gt};model_results={};rank={}
 for name in ('ffs','unidepth'):
  folder=base/'learned_reference/m3ed'/name
  if not (folder/'result.json').exists():continue
  result=json.loads((folder/'result.json').read_text());model_results[name]=result
  rows=json.loads((folder/'reference_predictions.json').read_text());pred=np.full(len(gt),np.nan);confidence=np.full(len(gt),np.nan)
  for row in rows:
   i=row['observation'];pred[i]=row['predicted_depth_m']
   if row['predicted_error_rank'] is not None:confidence[i]=row['predicted_error_rank']
  assert np.isfinite(pred).all(),'Every exported observation must have a prediction; nonpositive depth is rejected below'
  ratios[name]=pred/gt
  if name=='unidepth':
   coefficients=[]
   for frame in np.unique(z['frame']):
    mask=z['frame']==frame
    if mask.sum()<10:continue
    error=np.abs(np.log(ratios[name][mask])-np.median(np.log(ratios[name][mask])))
    coefficients.append(float(spearmanr(confidence[mask],error).statistic))
   rank[name]=dict(median_per_frame_Spearman_error_rank_vs_scale_invariant_error=float(np.nanmedian(coefficients)),frames=len(coefficients),scope='exploratory within-frame ranking only; not calibrated noise or independent samples')
 paired=common.copy()
 for ratio in ratios.values():paired&=np.isfinite(ratio)&(ratio>0)
 methods={name:dict(common_stereo=stats(ratio,paired)) for name,ratio in ratios.items()}
 for name in model_results:
  methods[name].update(all_quality=stats(ratios[name],np.ones(len(gt),bool)),missing_stereo=stats(ratios[name],~common))
 windows=[]
 for w in np.unique(window):
  mask=paired&(window==w)
  if not mask.any():continue
  windows.append(dict(window=int(w),methods={name:stats(ratio,mask) for name,ratio in ratios.items()}))
 result=dict(methods=methods,windows=windows,confidence_ranking=rank,reference_points=len(np.unique(point)),reference_observations=len(gt),common_stereo_observations=int(common.sum()),common_stereo_points=len(np.unique(point[common])),paired_valid_observations=int(paired.sum()),paired_valid_points=len(np.unique(point[paired])),frames=len(np.unique(z['frame'])),model_task_ids={k:v['task_id'] for k,v in model_results.items()},scope='Offline selected77frames from fixed8windows; quality-gated GT+CT3 multiview triangulation reference, not measured LiDAR depth truth. No GT in NN input or odometry; no trajectory APE claim.',reference_reproduction=json.loads((D/'reference-independent-check.json').read_text()))
 (D/'reference-comparison.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(evaluate(),indent=2))
