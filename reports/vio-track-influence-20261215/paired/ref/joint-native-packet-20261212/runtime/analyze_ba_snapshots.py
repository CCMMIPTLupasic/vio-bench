"""CPU-only point-group counterfactuals on recorded BA systems.

GT scores are one local update with fixed control alignment; not a filtered
trajectory rerun. Pose information is measured after eliminating point depths.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from ba_audit import normal_system,solve_system
from audit_point_regions import texture_maps


def rigid_align(p,g):
    a,b=p.mean(0),g.mean(0)
    u,_,vt=np.linalg.svd((g-b).T@(p-a))
    r=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    return r,b-r@a


def body_points(camera_cw,transform_camera_body,arm):
    t=np.repeat(np.eye(4)[None],len(camera_cw),axis=0)
    t[:,:3,:3]=Rotation.from_quat(camera_cw[:,3:7]).as_matrix()
    t[:,:3,3]=camera_cw[:,:3]
    body=np.linalg.inv(t)@transform_camera_body
    return body[:,:3,3]+body[:,:3,:3]@arm,body[:,:3,:3]


def retract(poses,dx,fixed):
    out=poses.copy().astype(float)
    for k,d in enumerate(dx,start=fixed):
        v,w=d[:3],d[3:];theta=np.linalg.norm(w)
        K=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])
        V=np.eye(3)+(.5 if theta<1e-8 else (1-np.cos(theta))/theta**2)*K+(1/6 if theta<1e-8 else (theta-np.sin(theta))/theta**3)*(K@K)
        R=Rotation.from_rotvec(w).as_matrix()
        out[k,:3]=R@poses[k,:3]+V@v
        out[k,3:]= (Rotation.from_matrix(R)*Rotation.from_quat(poses[k,3:])).as_quat()
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--prep',type=Path,required=True)
    ap.add_argument('--dataset',choices=['rosario','m3ed'],required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    import yaml
    cal=yaml.safe_load((a.prep/'intrinsics.yaml').read_text());H=cal['height'];Tcb=np.linalg.inv(cal['T_imu_rect'])
    arm=np.zeros(3)
    if (a.prep/'lever.yaml').exists():arm=np.array(yaml.safe_load((a.prep/'lever.yaml').read_text())['prism']['position_in_imu'])
    gt=np.loadtxt(a.prep/'gt_tum.txt');est=np.loadtxt(a.run/'traj_tum.txt')
    pe=est[:,1:4]+Rotation.from_quat(est[:,4:8]).apply(arm)
    inside=(gt[:,0]>=est[0,0])&(gt[:,0]<=est[-1,0]);gg=gt[inside]
    pi=np.column_stack([np.interp(gg[:,0],est[:,0],pe[:,k]) for k in range(3)])
    Ralign,talign=rigid_align(pi,gg[:,1:4])
    control_ape=float(np.sqrt(np.mean(np.sum((pi@Ralign.T+talign-gg[:,1:4])**2,axis=1))))
    gt_rot=None;Rrot=None
    if a.dataset=='m3ed':
        gt_rot=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))
        idx=(est[:,0]>=gt[0,0])&(est[:,0]<=gt[-1,0])
        rg=gt_rot(est[idx,0]).as_matrix();re=Rotation.from_quat(est[idx,4:8]).as_matrix()
        u,_,vt=np.linalg.svd(np.einsum('nij,nkj->ik',rg,re))
        Rrot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    rows=[line.split(',')[1] for line in (a.prep/'mav0/cam0/data.csv').read_text().splitlines() if line and not line.startswith('#')]

    @lru_cache(maxsize=32)
    def maps(fi):
        image=cv2.imread(str(a.prep/'mav0/cam0/data'/rows[fi]),cv2.IMREAD_GRAYSCALE)
        return texture_maps(image)

    def gt_score(s,solution):
        fixed=int(s['fixedp']);poses=retract(s['poses_cw'],solution['delta_pose'],fixed)
        p,r=body_points(poses,Tcb,arm);ts=s['timestamps'];mask=(ts>=gt[0,0])&(ts<=gt[-1,0]);mask[:fixed]=False
        query=ts[mask]
        pg=np.column_stack([np.interp(query,gt[:,0],gt[:,k]) for k in (1,2,3)])
        err=p[mask]@Ralign.T+talign-pg
        result={'position_rmse_m':float(np.sqrt(np.mean(np.sum(err*err,axis=1)))),'n_gt':int(mask.sum())}
        if gt_rot is not None:
            er=gt_rot(query).as_matrix().transpose(0,2,1)@(Rrot@r[mask])
            ang=Rotation.from_matrix(er).magnitude()*180/np.pi
            result['orientation_rmse_deg']=float(np.sqrt(np.mean(ang*ang)))
        return result

    tracking=[]
    for f in sorted((a.run/'tracking_audit').glob('*.npz')):
        z=np.load(f);queries=z['queries'][0];xy=queries[:,1:3]
        variance=z['coords_vars'][0];weights=z['weights'][0].reshape(len(variance),-1,2)
        accepted=np.any(weights>0,axis=-1)
        low=np.zeros(len(queries),dtype=bool)
        for t in np.unique(queries[:,0].astype(int)):
            ids=np.flatnonzero(queries[:,0].astype(int)==t)
            _,_,eig=maps(int(z['window_start'])+int(t))
            x=np.clip(np.rint(xy[ids,0]).astype(int),0,cal['width']-1)
            y=np.clip(np.rint(xy[ids,1]).astype(int),0,H-1)
            low[ids]=eig[y,x]<1e-5
        groups={'top20':xy[:,1]<.2*H,'middle40_60':(xy[:,1]>=.4*H)&(xy[:,1]<.6*H),'low_texture':low}
        row={'frame':int(z['frame']),'groups':{}}
        for name,mask in groups.items():
            valid=accepted[:,mask];v=variance[:,mask]
            row['groups'][name]=dict(points=int(mask.sum()),accept_fraction=float(valid.mean()) if valid.size else None,
                uncertainty_median=float(np.median(v)) if v.size else None,
                accepted_uncertainty_median=float(np.median(v[valid])) if valid.any() else None)
        tracking.append(row)

    records=[]
    for f in sorted((a.run/'ba_audit').glob('*.npz')):
        s=np.load(f);q=normal_system(s);all_solution=solve_system(q)
        parity=np.max(np.abs(all_solution['delta_pose']-s['delta_pose_gpu']))
        if not np.allclose(all_solution['delta_pose'],s['delta_pose_gpu'],rtol=.005,atol=1e-5):raise ValueError(f'Parity failed {f.name}')
        pid=s['point_ids'].astype(int);anchors=pid//100;uv=s['point_uvrho'][:,:2]
        lambdas=np.zeros(len(pid));bright=np.zeros(len(pid),dtype=bool)
        for fi in np.unique(anchors):
            ids=np.flatnonzero(anchors==fi);mean,std,eig=maps(int(fi));x=np.clip(np.rint(uv[ids,0]).astype(int),0,cal['width']-1);y=np.clip(np.rint(uv[ids,1]).astype(int),0,H-1)
            lambdas[ids]=eig[y,x];bright[ids]=(mean[y,x]>.8)&(std[y,x]<.04)
        base_gt=gt_score(s,all_solution)
        idxT=np.arange(len(q['y'])).reshape(-1,6)[:,:3].ravel();idxR=np.arange(len(q['y'])).reshape(-1,6)[:,3:].ravel()
        ww=s['effective_weights'].sum(1);cost=(s['effective_weights']*s['residual']**2).sum(1)
        groups={'top20':uv[:,1]<.2*H,'low_texture':lambdas<1e-5,'bright_flat_upper40':bright&(uv[:,1]<.4*H)}
        cases={}
        for name,mask in groups.items():
            ids=pid[mask];drop=normal_system(s,ids);sol=solve_system(drop);score=gt_score(s,sol)
            edge=np.isin(s['kk'],ids)
            diff=sol['delta_pose']-all_solution['delta_pose']
            case=dict(point_count=len(ids),weight_share=float(ww[edge].sum()/max(ww.sum(),1e-20)),quadratic_share=float(cost[edge].sum()/max(cost.sum(),1e-20)),
                translation_update_change=float(np.linalg.norm(diff[:,:3])),rotation_update_change_rad=float(np.linalg.norm(diff[:,3:])),
                position_rmse_delta_m=score['position_rmse_m']-base_gt['position_rmse_m'],
                schur_translation_share=float((np.diag(q['S'])[idxT].sum()-np.diag(drop['S'])[idxT].sum())/max(np.diag(q['S'])[idxT].sum(),1e-20)),
                schur_rotation_share=float((np.diag(q['S'])[idxR].sum()-np.diag(drop['S'])[idxR].sum())/max(np.diag(q['S'])[idxR].sum(),1e-20)))
            if 'orientation_rmse_deg' in score:case['orientation_rmse_delta_deg']=score['orientation_rmse_deg']-base_gt['orientation_rmse_deg']
            rng=np.random.default_rng(int(s['frame']))
            random_ids=rng.choice(pid,len(ids),replace=False)
            random_q=normal_system(s,random_ids);random_solution=solve_system(random_q);random_gt=gt_score(s,random_solution)
            random_diff=random_solution['delta_pose']-all_solution['delta_pose']
            case['random_equal_count']=dict(position_rmse_delta_m=random_gt['position_rmse_m']-base_gt['position_rmse_m'],
                 translation_update_change=float(np.linalg.norm(random_diff[:,:3])),rotation_update_change_rad=float(np.linalg.norm(random_diff[:,3:])))
            if 'orientation_rmse_deg' in random_gt:case['random_equal_count']['orientation_rmse_delta_deg']=random_gt['orientation_rmse_deg']-base_gt['orientation_rmse_deg']
            cases[name]=case
        records.append(dict(frame=int(s['frame']),cpu_gpu_max_abs=float(parity),base_gt=base_gt,cases=cases))
        if len(records)%8==0:print('ANALYZED',a.dataset,len(records),flush=True)
    summary={}
    for group in records[0]['cases']:
        keys=[k for k,v in records[0]['cases'][group].items() if isinstance(v,(int,float))]
        summary[group]={k:float(np.median([r['cases'][group][k] for r in records])) for k in keys}
        summary[group]['random_position_delta_m']=float(np.median([r['cases'][group]['random_equal_count']['position_rmse_delta_m'] for r in records]))
        summary[group]['position_improved_fraction']=float(np.mean([r['cases'][group]['position_rmse_delta_m']<0 for r in records]))
    tracking_summary={}
    if tracking:
        for group in tracking[0]['groups']:
            tracking_summary[group]={k:float(np.median([r['groups'][group][k] for r in tracking if r['groups'][group][k] is not None]))
                for k in ('points','accept_fraction','uncertainty_median','accepted_uncertainty_median')}
    result=dict(dataset=a.dataset,windows=len(records),control_full_ape_se3_m=control_ape,summary=summary,records=records,
                tracking_summary=tracking_summary,tracking_records=tracking,
                limitations='Frozen final local linearization; fixed control alignment; correlated windows, n=1; random matches count only; not an end-to-end filtering result.',gpu_imported='torch' in sys.modules)
    assert 'torch' not in sys.modules
    (a.out/'counterfactuals.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True)


if __name__=='__main__':main()
