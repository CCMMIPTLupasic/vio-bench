"""One evaluation protocol for stereo frontend variants (CPU only)."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval'))
from camera_shape_eval import evaluate as shape_evaluate
from speed_eval import speed_errors


def rigid(p,g):
    pc,gc=p.mean(0),g.mean(0);u,_,vt=np.linalg.svd((g-gc).T@(p-pc))
    r=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    return r,gc-r@pc


def ordinary_sim3(p,g):
    """Positive Sim(3) on GT-point positions, including the applied metric lever.

    Evaluation only: this coefficient never changes the VO output or inputs.
    """
    pc=p-p.mean(0);gc=g-g.mean(0)
    variance=np.mean(np.sum(pc*pc,axis=1))
    if variance<1e-12:raise ValueError('Stationary estimate has no observable Sim3 scale')
    u,s,vt=np.linalg.svd(pc.T@gc/len(p));sign=np.ones(3)
    sign[-1]=np.linalg.det(vt.T@u.T)
    scale=float(np.sum(s*sign)/variance)
    if not np.isfinite(scale) or scale<=0:raise ValueError('Nonpositive Sim3 scale')
    R=vt.T@np.diag(sign)@u.T
    error=np.linalg.norm(scale*pc@R.T-gc,axis=1)
    return dict(APE_Sim3_m=float(np.sqrt(np.mean(error**2))),scale=scale,n=len(p),
        protocol='Ordinary positive Sim3 on same matched estimatedGTpoint; evaluation only')


def evaluate(asl,out,dataset,input_stride=1):
    if input_stride not in (1,2):raise ValueError('Evaluation supports prepared stride1/2; larger strides need a registered interpolation policy')
    asl,out=Path(asl),Path(out)
    est=np.loadtxt(out/'traj_tum.txt',ndmin=2);gt=np.loadtxt(asl/'gt_tum.txt',ndmin=2)
    if not np.isfinite(est).all() or np.any(np.diff(est[:,0])<=0):raise ValueError('Invalid trajectory')
    gt=gt[np.isfinite(gt).all(1)];gt=gt[np.r_[True,np.diff(gt[:,0])>0]]
    gt=gt[np.r_[True,np.any(np.diff(gt[:,1:4],axis=0)!=0,axis=1)]]
    arm=np.array(yaml.safe_load((asl/'lever.yaml').read_text())['prism']['position_in_imu']) if (asl/'lever.yaml').exists() else np.zeros(3)
    rot=Rotation.from_quat(est[:,4:8]);position=est[:,1:4]+rot.apply(arm)
    matched=gt[(gt[:,0]>=est[0,0])&(gt[:,0]<=est[-1,0])]
    possible=len(matched);maxgap=.5 if dataset=='rosario' else .3
    idx=np.clip(np.searchsorted(est[:,0],matched[:,0],side='right'),1,len(est)-1)
    matched=matched[(est[idx,0]-est[idx-1,0])<=maxgap+1e-6]
    if len(matched)<8:raise ValueError('Too few matched GT positions')
    ts=matched[:,0];pe=np.column_stack([np.interp(ts,est[:,0],position[:,i]) for i in range(3)])
    R,t=rigid(pe,matched[:,1:4]);aligned=pe@R.T+t
    error=np.linalg.norm(aligned-matched[:,1:4],axis=1)
    rows=[line for line in (asl/'mav0/cam0/data.csv').read_text().splitlines() if line and not line.startswith('#')]
    selected=len(rows[::input_stride])
    result=dict(frames=len(est),selected_frames=selected,coverage=len(est)/selected,n_gt_matched=len(matched),
        matched_fraction_in_span=len(matched)/possible,ape_se3_rmse_m=float(np.sqrt(np.mean(error**2))),
        ape_se3_median_m=float(np.median(error)),max_interpolation_gap_s=maxgap,metric_alignment='SE3, no GT scale')
    try:result['sim3']=ordinary_sim3(pe,matched[:,1:4])
    except (ValueError,FloatingPointError) as sim_error:result['sim3_unavailable_reason']=str(sim_error)
    if input_stride!=1:result.update(prepared_frames=len(rows),prepared_input_stride=input_stride,output_fraction_of_prepared=len(est)/len(rows))
    if dataset=='m3ed' and np.linalg.matrix_rank(pe-pe.mean(0))>=2:
        er=Rotation.from_quat(matched[:,4:8]).inv()*Rotation.from_matrix(R)*Slerp(est[:,0],rot)(ts)
        angle=er.magnitude()*180/np.pi;result['orientation_rmse_deg']=float(np.sqrt(np.mean(angle**2)))
    if min(gt[-1,0],est[-1,0])-max(gt[0,0],est[0,0])>3.1:
        try:result['speed']=speed_errors(gt[:,0],gt[:,1:4],est[:,0],position)
        except (ValueError,IndexError):result['speed_unavailable_reason']='No moving GT chord in this prefix'
    # Reconstruct camera before any GT scale fit: camera/body offset is metric.
    I=yaml.safe_load((asl/'intrinsics.yaml').read_text());Tbc=np.asarray(I['T_imu_rect'])
    rc=rot.as_matrix()@Tbc[:3,:3];pc=est[:,1:4]+rot.apply(Tbc[:3,3])
    camera=np.column_stack([est[:,0],pc,Rotation.from_matrix(rc).as_quat()])
    Tcb=np.linalg.inv(Tbc);lever=Tcb[:3,:3]@arm+Tcb[:3,3]
    if np.mean(np.sum((pc-pc.mean(0))**2,axis=1))<1e-12:
        result['shape_unavailable_reason']='Degenerate stationary estimate; metric APE is retained'
    else:
        try:result['shape'],_=shape_evaluate(camera,gt,lever,maxgap+1e-6)
        except (ValueError,FloatingPointError) as shape_error:result['shape_unavailable_reason']=str(shape_error)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    np.savetxt(out/'matched_position_eval.txt',np.column_stack([ts,aligned,matched[:,1:4],error]))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--asl',required=True);p.add_argument('--out',required=True)
    p.add_argument('--dataset',choices=['rosario','m3ed','rover'],required=True);a=p.parse_args()
    print(json.dumps(evaluate(a.asl,a.out,a.dataset),indent=2))
