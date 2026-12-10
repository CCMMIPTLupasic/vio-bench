"""Position APE on shared GT timestamps, per-variant SE3 alignment, scale fixed1."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from evo.core.sync import matching_time_indices


def checked(value):
    a=np.asarray(value,dtype=float)
    if a.ndim!=2 or a.shape[1]<4 or len(a)<2 or not np.isfinite(a[:,:4]).all() or np.any(np.diff(a[:,0])<=0):
        raise ValueError('Need finite position trajectories with strictly increasing timestamps')
    return a[:,:4]


def compare(gt,estimates,max_diff,t_offset):
    if not estimates or not np.isfinite([max_diff,t_offset]).all() or max_diff<=0:raise ValueError('Invalid association configuration')
    gt=checked(gt);associations={};arrays={}
    for label,est in estimates.items():
        arrays[label]=checked(est)
        ii,jj=matching_time_indices(gt[:,0],arrays[label][:,0]+t_offset,max_diff=max_diff)
        # evo's nearest-neighbour helper may reuse one estimate for dense GT.
        # Retain its closest GT partner only: every matched pose counts once.
        unique={}
        for i,j in zip(ii,jj):
            candidate=(abs(gt[i,0]-(arrays[label][j,0]+t_offset)),i)
            if j not in unique or candidate<unique[j]:unique[j]=candidate
        associations[label]={i:j for j,(_,i) in unique.items()}
    shared=sorted(set.intersection(*(set(a) for a in associations.values())))
    if len(shared)<3:raise ValueError('Fewer than3 common GT samples; no comparable APE')
    target=gt[shared,1:4];target_mean=target.mean(0);variants={}
    for label,a in associations.items():
        est=arrays[label][[a[i] for i in shared],1:4];est_mean=est.mean(0)
        # Explicit contraction avoids spurious Accelerate BLAS floating-point
        # flags on long N-by-3 arrays (NumPy 2 / macOS). Same SE3 objective.
        u,_,vt=np.linalg.svd(np.einsum('ni,nj->ij',est-est_mean,target-target_mean))
        if np.linalg.det(vt.T@u.T)<0:vt[-1]*=-1
        rotation=vt.T@u.T;translation=target_mean-rotation@est_mean
        errors=np.linalg.norm(np.einsum('ij,nj->ni',rotation,est)+translation-target,axis=1)
        variants[label]=dict(ape_rmse_m=float(np.sqrt(np.mean(errors**2))),ape_median_m=float(np.median(errors)),
            matched_before_common=len(a),estimate_samples=len(arrays[label]),rotation=rotation.tolist(),translation_m=translation.tolist())
    return dict(schema=1,metric='position APE, SE3 alignment per variant on identical GT support',alignment_scale=1.,
                association='GT nearest estimate, retain closest GT per distinct estimate; common intersection',
                GT_samples=len(gt),common_samples=len(shared),common_GT_timestamps_s=gt[shared,0].tolist(),
                max_diff_s=max_diff,estimate_time_offset_s=t_offset,variants=variants)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--gt',required=True);ap.add_argument('--est',nargs='+',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--max-diff',type=float,default=.02);ap.add_argument('--t-offset',type=float,default=0.)
    a=ap.parse_args();paths={}
    for value in a.est:
        label,sep,path=value.partition('=')
        if not sep or not label or label in paths:ap.error('Use unique LABEL=trajectory.txt specifications')
        paths[label]=path
    result=compare(np.loadtxt(a.gt,ndmin=2),{k:np.loadtxt(v,ndmin=2) for k,v in paths.items()},a.max_diff,a.t_offset)
    result['input_sha256']={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in dict(paths,GT=a.gt).items()}
    target=Path(a.out)
    if target.exists():raise ValueError('Evaluation output must be new')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['ape_rmse_m'] for k,v in result['variants'].items()},indent=2))


if __name__=='__main__':main()
