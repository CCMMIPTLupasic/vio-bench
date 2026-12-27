"""CPU photometric check of CoTracker/SP displacement; LK is a proxy, not GT."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prep',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sparse-stereo',action='store_true',help='additional CPU sparse stereo LK and free-rotation diagnostic')
    p.add_argument('--free-rotation',action='store_true',help='PnP on original near temporal subset, independent of sparse-stereo gate')
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
    if hasattr(os,'sched_setaffinity'):
        cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cores[6:8] if len(cores)>8 else cores[-2:])
    from clearml import Task
    kind='free_rotation_audit' if a.free_rotation else ('sparse_stereo_audit' if a.sparse_stereo else 'photometric_flow_audit')
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/{kind}_cpu_20261106',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','scale-diagnosis','HIG-115']);a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'clearml_task_id.txt').write_text(task.id)
    task.connect(dict(source_task=(a.run/'clearml_task_id.txt').read_text().strip(),windows=8,frame_step=2,
        LK_window=21,LK_levels=3,FB_max_px=.5,NCC_min=.9,patch=9,translation_flow_min_px=1,near_disparity_px=8,
        GT_used='evaluation only; not in LK or translation fit',rotation='source estimated camera rotations, not independent truth',
        sparse_stereo=a.sparse_stereo,free_rotation=a.free_rotation,stereo_LK_gate='FB<=.5px, abs vertical<=.5px, NCC>=.9; stereo d>=4px; initial SGBM>=8px',
        free_rotation_diagnostic='solvePnPRansac EPNP100trials 1.5px, iterative refinement, independent estimated rotation'))
    failure=None
    try:
        import cv2,numpy as np,yaml
        from scipy.spatial.transform import Rotation
        from depth_policy import stereo_matcher
        from score_frontend import rigid
        cv2.setNumThreads(1);I=yaml.safe_load((a.prep/'intrinsics.yaml').read_text());K=np.array([[I['fx'],0,I['cx']],[0,I['fy'],I['cy']],[0,0,1.]])
        fB=I['fx']*I['baseline_m'];nd=int(np.clip(np.ceil(fB/.3/16)*16,64,128));sgbm=stereo_matcher(cv2,nd)
        rows=[x.split(',') for x in (a.prep/'mav0/cam0/data.csv').read_text().splitlines() if x and not x.startswith('#')]
        est=np.loadtxt(a.run/'traj_tum.txt');assert len(est)==len(rows)
        Rcam=Rotation.from_quat(est[:,4:8]).as_matrix()@np.asarray(I['T_imu_rect'])[:3,:3]
        Tbc=np.asarray(I['T_imu_rect']);Tcb=np.linalg.inv(Tbc)
        arm=np.asarray(yaml.safe_load((a.prep/'lever.yaml').read_text())['prism']['position_in_imu']) if (a.prep/'lever.yaml').exists() else np.zeros(3)
        body_rot=Rotation.from_quat(est[:,4:8]);prism=est[:,1:4]+body_rot.apply(arm)
        pc=est[:,1:4]+body_rot.apply(Tbc[:3,3]);lever_cam=Tcb[:3,:3]@arm+Tcb[:3,3]
        metric=np.loadtxt(a.run/'matched_position_eval.txt');interpolated=np.column_stack([np.interp(metric[:,0],est[:,0],prism[:,j]) for j in range(3)])
        Ra,_=rigid(interpolated,metric[:,4:7]);gt=np.loadtxt(a.prep/'gt_tum.txt');gt=gt[np.r_[True,np.diff(gt[:,0])>0]]
        def gt_point(t):return np.array([np.interp(t,gt[:,0],gt[:,j]) for j in (1,2,3)])
        def fit_translation(xy,depth,pred,R,rng):
            X=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T*depth[:,None];Y=X@R.T
            norm=np.column_stack([(pred[:,0]-I['cx'])/I['fx'],(pred[:,1]-I['cy'])/I['fy']])
            A=np.zeros((len(xy),2,3));A[:,0,0]=1;A[:,1,1]=1;A[:,:,2]=-norm
            b=norm*Y[:,2,None]-Y[:,:2]
            def solve(mask,z):
                w=1/np.maximum(z,.05);return np.linalg.lstsq((A[mask]*w[mask,None,None]).reshape(-1,3),(b[mask]*w[mask,None]).ravel(),rcond=None)[0]
            def error(t):
                v=Y+t;uv=(v@K.T);uv=uv[:,:2]/uv[:,2,None]
                e=np.linalg.norm(uv-pred,axis=1);e[v[:,2]<=.05]=np.inf;return e
            best=None;score=(-1,-np.inf)
            for _ in range(64):
                mask=np.zeros(len(xy),bool);mask[rng.choice(len(xy),3,replace=False)]=True
                t=solve(mask,Y[:,2]);e=error(t);inlier=e<1.5;s=(int(inlier.sum()),-float(np.median(e)))
                if s>score:best=(t,inlier);score=s
            t,mask=best
            if mask.sum()<6:return None
            for _ in range(3):t=solve(mask,Y[:,2]+t[2]);mask=error(t)<1.5
            if mask.sum()<6:return None
            return float(np.linalg.norm(t)),int(mask.sum())
        cache=sorted((a.run/'track_cache').glob('frame_*.npz'));cache=[f for f in cache if int(f.stem.split('_')[-1])>=32]
        selected=[cache[i] for i in np.linspace(0,len(cache)-1,8,dtype=int)];samples=[];records=[];images={};disps={};speed_pairs=[];stereo_pairs=[];stereo_samples=[]
        def image(frame):
            if frame not in images:images[frame]=cv2.imread(str(a.prep/'mav0/cam0/data'/rows[frame][1]),0)
            return images[frame]
        def disparity(frame):
            if frame not in disps:disps[frame]=sgbm.compute(image(frame),cv2.imread(str(a.prep/'mav0/cam1/data'/rows[frame][1]),0)).astype(float)/16
            return disps[frame]
        def ncc(im,p,other,q):
            x=cv2.getRectSubPix(im,(9,9),tuple(map(float,p))).astype(float);y=cv2.getRectSubPix(other,(9,9),tuple(map(float,q))).astype(float)
            x-=x.mean();y-=y.mean();return float(np.sum(x*y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))
        lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
        def independent_pnp(xy,depth,pred):
            X=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T*depth[:,None]
            cv2.setRNGSeed(0)
            ok,rv,tv,inliers=cv2.solvePnPRansac(X.astype(np.float64),pred.astype(np.float64),K,None,
                iterationsCount=100,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<6:return None
            ids=inliers[:,0];ok,rv,tv=cv2.solvePnP(X[ids].astype(np.float64),pred[ids].astype(np.float64),K,None,rv,tv,True,flags=cv2.SOLVEPNP_ITERATIVE)
            return float(np.linalg.norm(tv)) if ok else None
        for path in selected:
            z=np.load(path);q=z['queries'][0];co=z['tracks'][0];vis=z['visibility'][0];T=len(co)
            fid=int(path.stem.split('_')[-1]);start=fid-T;before=len(samples)
            for qt in np.unique(q[:,0]).astype(int):
                qt=int(qt)
                target=qt+2
                if target>=T:continue
                ids=np.flatnonzero((q[:,0]==qt)&(vis[target]>0));source_frame=start+qt;target_frame=start+target
                check=np.load(a.run/'query_points'/f'frame_{source_frame:06d}.npz')
                ids=ids[check['valid'][ids%100]]
                if len(ids)<4:continue
                xy=q[ids,1:].astype(np.float32);pred=co[target,ids].astype(np.float32)
                np.testing.assert_allclose(xy,check['xy'][ids%100],atol=1e-4)
                left,right=image(source_frame),image(target_frame);h,w=left.shape
                bounds=(pred[:,0]>12)&(pred[:,0]<w-12)&(pred[:,1]>12)&(pred[:,1]<h-12)
                xy,pred,ids=xy[bounds],pred[bounds],ids[bounds]
                if len(ids)<4:continue
                refined,status,_=cv2.calcOpticalFlowPyrLK(left,right,xy[:,None],pred[:,None].copy(),**lk)
                back,reverse,_=cv2.calcOpticalFlowPyrLK(right,left,refined,xy[:,None].copy(),**lk)
                refined=refined[:,0];fb=np.linalg.norm(back[:,0]-xy,axis=1)
                good=status[:,0].astype(bool)&reverse[:,0].astype(bool)&(fb<=.5)&np.isfinite(refined).all(1)
                good&=(refined[:,0]>12)&(refined[:,0]<w-12)&(refined[:,1]>12)&(refined[:,1]<h-12)
                rays=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T
                rotated=rays@(Rcam[target_frame].T@Rcam[source_frame]).T
                rotxy=(rotated@K.T);rotxy=rotxy[:,:2]/rotxy[:,2,None]
                co_t=pred-rotxy;lk_t=refined-rotxy
                near_indices=[]
                for i in np.flatnonzero(good):
                    after=ncc(left,xy[i],right,refined[i]);old=ncc(left,xy[i],right,pred[i]);mag=float(np.linalg.norm(lk_t[i]))
                    if after<.9 or mag<1:continue
                    x,y=np.rint(xy[i]).astype(int);d=float(disparity(source_frame)[y,x])
                    ratio=float(np.dot(co_t[i],lk_t[i])/np.dot(lk_t[i],lk_t[i]))
                    samples.append([fid,source_frame,target_frame,int(ids[i]%100),d,ratio,float(np.linalg.norm(refined[i]-pred[i])),old,after,float(fb[i])])
                    if d>=8:near_indices.append(i)
                if len(near_indices)>=6:
                    R21=Rcam[target_frame].T@Rcam[source_frame]
                    angle=np.degrees(np.arccos(np.clip((np.trace(R21)-1)/2,-1,1)))
                    dt=est[target_frame,0]-est[source_frame,0]
                    delta=gt_point(est[target_frame,0])-gt_point(est[source_frame,0])-Ra@(Rcam[target_frame]-Rcam[source_frame])@lever_cam
                    truth=float(np.linalg.norm(delta)/dt)
                    if angle<=2 and truth>.1:
                        subset=np.asarray(near_indices);uv=np.rint(xy[subset]).astype(int);d=disparity(source_frame)[uv[:,1],uv[:,0]];depth=fB/d
                        c=fit_translation(xy[subset],depth,pred[subset],R21,np.random.default_rng(fid+source_frame))
                        l=fit_translation(xy[subset],depth,refined[subset],R21,np.random.default_rng(fid+source_frame))
                        if c and l:
                            record=dict(source_frame=source_frame,target_frame=target_frame,n=len(subset),
                                BA_ratio=float(np.linalg.norm(pc[target_frame]-pc[source_frame])/dt/truth),
                                stereo_CoTracker_ratio=c[0]/dt/truth,stereo_LK_ratio=l[0]/dt/truth,CoTracker_inliers=c[1],LK_inliers=l[1])
                            if a.free_rotation:
                                for key,obs in [('freeR_CoTracker_ratio',pred[subset]),('freeR_LK_ratio',refined[subset])]:
                                    value=independent_pnp(xy[subset],depth,obs)
                                    if value is not None:record[key]=value/dt/truth
                            speed_pairs.append(record)
                        if a.sparse_stereo:
                            right_stereo=cv2.imread(str(a.prep/'mav0/cam1/data'/rows[source_frame][1]),0)
                            leftpts=xy[subset];guess=leftpts.copy();guess[:,0]-=d
                            st,ok1,_=cv2.calcOpticalFlowPyrLK(left,right_stereo,leftpts[:,None],guess[:,None].copy(),**lk)
                            backst,ok2,_=cv2.calcOpticalFlowPyrLK(right_stereo,left,st,leftpts[:,None].copy(),**lk)
                            st=st[:,0];sd=leftpts[:,0]-st[:,0]
                            sg=ok1[:,0].astype(bool)&ok2[:,0].astype(bool)&np.isfinite(st).all(1)
                            sg&=(np.linalg.norm(backst[:,0]-leftpts,axis=1)<=.5)&(abs(st[:,1]-leftpts[:,1])<=.5)&(sd>=4)
                            sg&=(st[:,0]>12)&(st[:,0]<w-12)&(st[:,1]>12)&(st[:,1]<h-12)
                            for k in np.flatnonzero(sg):
                                if ncc(left,leftpts[k],right_stereo,st[k])<.9:sg[k]=False
                            for k in np.flatnonzero(sg):stereo_samples.append([source_frame,int(ids[subset[k]]%100),float(d[k]),float(sd[k])])
                            if sg.sum()>=6:
                                uv0=leftpts[sg];co0=pred[subset][sg];lk0=refined[subset][sg]
                                rawdepth=fB/d[sg];newdepth=fB/sd[sg]
                                cases={}
                                for name,dep,obs in [('raw_co',rawdepth,co0),('raw_timeLK',rawdepth,lk0),('sparse_co',newdepth,co0),('sparse_timeLK',newdepth,lk0)]:
                                    fitted=fit_translation(uv0,dep,obs,R21,np.random.default_rng(fid+source_frame))
                                    if fitted:cases[name]=fitted[0]/dt/truth
                                    free=independent_pnp(uv0,dep,obs)
                                    if free is not None:cases['freeR_'+name]=free/dt/truth
                                stereo_pairs.append(dict(source_frame=source_frame,target_frame=target_frame,n=int(sg.sum()),cases=cases,
                                    BA_ratio=float(np.linalg.norm(pc[target_frame]-pc[source_frame])/dt/truth)))
            records.append(dict(prediction=fid,retained=len(samples)-before));print('FLOW_AUDIT',a.dataset,fid,len(samples),flush=True)
        data=np.asarray(samples);near=data[:,4]>=8
        summary=dict(dataset=a.dataset,samples=len(samples),near_samples=int(near.sum()),windows=records,
            projected_flow_ratio_median=float(np.median(data[:,5])),near_projected_flow_ratio_median=float(np.median(data[near,5])) if near.any() else None,
            near_ratio_p10=float(np.quantile(data[near,5],.1)) if near.any() else None,near_ratio_p90=float(np.quantile(data[near,5],.9)) if near.any() else None,
            median_correction_px=float(np.median(data[:,6])),near_median_correction_px=float(np.median(data[near,6])) if near.any() else None,
            median_NCC_before=float(np.median(data[:,7])),median_NCC_after=float(np.median(data[:,8])),
            limitation='Photometric high-confidence subset only. LK is not GT; derotation uses method poses. Repeated/correlated points. No inference was changed.',torch_imported='torch' in sys.modules)
        summary['stereo_translation_pairs']=speed_pairs
        summary['stereo_translation_median_ratios']={key:float(np.median([row[key] for row in speed_pairs])) for key in ('BA_ratio','stereo_CoTracker_ratio','stereo_LK_ratio')} if speed_pairs else {}
        for key in ('freeR_CoTracker_ratio','freeR_LK_ratio'):
            values=[row[key] for row in speed_pairs if key in row]
            if values:summary['stereo_translation_median_ratios'][key]=float(np.median(values))
        summary['translation_comparison_limitation']='Near stereo points, estimated rotation fixed, <=2deg rotation and GT camera chord>0.1m/s. GT camera lever correction uses estimated attitudes aligned to GT; diagnostic only.'
        if a.sparse_stereo:
            summary['sparse_stereo_pairs']=stereo_pairs;summary['sparse_stereo_samples']=len(stereo_samples)
            summary['sparse_stereo_median_disparity_ratio']=float(np.median([s[3]/s[2] for s in stereo_samples])) if stereo_samples else None
            keys=sorted({k for pair in stereo_pairs for k in pair['cases']})
            summary['sparse_stereo_median_speed_ratios']={k:float(np.median([pair['cases'][k] for pair in stereo_pairs if k in pair['cases']])) for k in keys}
            np.savez_compressed(a.out/'stereo_samples.npz',rows=np.asarray(stereo_samples))
        assert not summary['torch_imported'];np.savez_compressed(a.out/'flow_samples.npz',rows=data)
        (a.out/'flow_audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
        for k in ('samples','near_samples','projected_flow_ratio_median','near_projected_flow_ratio_median','median_correction_px'):
            if summary[k] is not None:task.get_logger().report_single_value(k,summary[k])
    except BaseException as e:failure=e;(a.out/'error.txt').write_text(traceback.format_exc())
    finally:
        for f in list(a.out.iterdir())+[Path(__file__),Path(__file__).with_name('depth_policy.py')]:
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);tid=task.id;task.close()
        if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:150])
    if failure:raise failure


if __name__=='__main__':main()
