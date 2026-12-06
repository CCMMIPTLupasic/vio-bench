"""CPU-only audit of saved point masks/residuals against shared source images.

No neural inference. 'Huber weight' below is a reconstruction at factor retirement,
not the history of effective weights/Jacobians used in individual BA iterations.
Bright homogeneous pixels are a sky candidate, not semantic ground truth.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np


def texture_maps(image):
    gray = image.astype(np.float32)/255
    dx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    dy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    xx,yy,xy = [cv2.blur(z,(7,7)) for z in (dx*dx,dy*dy,dx*dy)]
    mineig = np.maximum(0,.5*(xx+yy)-np.sqrt((.5*(xx-yy))**2+xy**2))
    mean = cv2.blur(gray,(7,7))
    std = np.sqrt(np.maximum(0,cv2.blur(gray*gray,(7,7))-mean*mean))
    return mean,std,mineig


def describe(z,H,W,features):
    n,m = z['n_edge'].shape
    edges = z['edges']
    pid = edges[:,0].astype(int)
    r = edges[:,2:4]-edges[:,4:6]
    used = edges[:,6]>0
    known_valid = used & np.isfinite(r).all(1) & (np.linalg.norm(r,axis=1)<250)
    huber = np.minimum(1,1/np.maximum(np.abs(r),1e-20))*known_valid[:,None]
    # The true per-iteration depth/bounds mask is not in the historical dump.
    weight = np.bincount(pid,weights=huber.sum(1),minlength=n*m)
    cost = np.bincount(pid,weights=(huber*r*r).sum(1),minlength=n*m)
    count = np.bincount(pid,weights=used,minlength=n*m)
    edge_count = np.bincount(pid,minlength=n*m)
    feat=[]
    for fi,(mean,std,mineig) in features.items():
        uv=z['uv'][fi];x=np.clip(np.rint(uv[:,0]).astype(int),0,W-1);y=np.clip(np.rint(uv[:,1]).astype(int),0,H-1)
        for k in range(m):
            p=fi*m+k;lo=bool(mineig[y[k],x[k]]<1e-5)
            bright=bool(mean[y[k],x[k]]>.8 and std[y[k],x[k]]<.04)
            feat.append(dict(pid=p,frame=fi,u=float(uv[k,0]),v=float(uv[k,1]),y_norm=float(uv[k,1]/H),
                             brightness=float(mean[y[k],x[k]]),std7=float(std[y[k],x[k]]),lambda_min=float(mineig[y[k],x[k]]),
                             low_texture=lo,bright_flat=bright,tracked=bool(z['n_edge'][fi,k]>0),ever_positive=bool(z['n_used'][fi,k]>0),
                             n_positive=float(z['n_used'][fi,k]),n_factors=float(z['n_edge'][fi,k]),
                             residual_mean_px=float(z['res_sum'][fi,k]/max(z['n_used'][fi,k],1)),
                             stereo_ok=bool(z['stereo_ok'][fi,k]),
                             z_final=float(1/z['invd'][fi,k]) if z['invd'][fi,k]>0 else None,
                             huber_weight_sum=float(weight[p]),huber_quadratic_sum=float(cost[p]),
                             sampled_positive_factors=float(count[p]),sampled_factors=float(edge_count[p])))
    regions={
        'top20':lambda p:p['y_norm']<.2,
        'middle40_60':lambda p:.4<=p['y_norm']<.6,
        'bottom20':lambda p:p['y_norm']>=.8,
        'bright_flat_upper40':lambda p:p['y_norm']<.4 and p['bright_flat'],
        'low_texture':lambda p:p['low_texture'],
        'other_texture':lambda p:not p['low_texture'],
    }
    total_w=sum(p['huber_weight_sum'] for p in feat);total_c=sum(p['huber_quadratic_sum'] for p in feat)
    summary={}
    for name,pred in regions.items():
        group=[p for p in feat if p['tracked'] and pred(p)];pos=[p for p in group if p['ever_positive']]
        w=sum(p['huber_weight_sum'] for p in group);c=sum(p['huber_quadratic_sum'] for p in group);ct=sum(p['sampled_positive_factors'] for p in group)
        summary[name]=dict(tracked_points=len(group),ever_positive_points=len(pos),
            ever_positive_fraction=len(pos)/max(len(group),1),
            residual_mean_point_median_px=float(np.median([p['residual_mean_px'] for p in pos])) if pos else None,
            reconstructed_huber_weight_share=w/max(total_w,1e-20),
            reconstructed_huber_quadratic_share=c/max(total_c,1e-20),
            reconstructed_mean_huber_per_positive_coordinate=w/max(2*ct,1),
            stereo_valid_share=float(np.mean([p['stereo_ok'] for p in pos])) if pos else None)
    return summary,feat


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['m3ed','rosario'],required=True)
    ap.add_argument('--tasks',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data-root',type=Path,default=Path('/srv/mlteam/workspace'))
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    seq='tree_tunnel' if a.dataset=='m3ed' else 'sequence03'
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/{seq}/saved_point_region_audit_cpu_20261105',
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','saved-tracks','HIG-115','point-region-audit'])
    task.connect(dict(dataset=a.dataset,source='leapvo-select-v1 saved tracks',gpu_inference=False,
                      low_texture_lambda_min=1e-5,bright_flat_mean=.8,bright_flat_std=.04,
                      region_labels_are_proxies=True,weights_are_retirement_reconstruction=True))
    (a.out/'clearml_task_id.txt').write_text(task.id)
    try:
        rows=[r for r in json.loads(a.tasks.read_text()) if f'leapvo/{a.dataset}/{seq}/stereo_fp16_s3_sel_' in r['name']]
        token=Session().token
        dumps={}
        for row in rows:
            sel=row['name'].rsplit('_',1)[1]
            response=requests.get(row['artifacts']['tracks.npz']['url'],headers={'Authorization':'Bearer '+token},timeout=90)
            response.raise_for_status()
            import io
            z=np.load(io.BytesIO(response.content));dumps[sel]={k:z[k] for k in z.files}
        upstream=dumps['upstream'];M=int(upstream['M'])
        selected=np.unique((upstream['edges'][:,0]//M).astype(int))
        from run_upstream import M3ED,Rosario,geometry
        if a.dataset=='m3ed':
            src=M3ED(a.data_root)
            source_indices=upstream['raw_index'][selected].astype(int)
            names=np.array([int(Path(str(x)).stem) for x in upstream['frame_file'][selected]])
            if not np.array_equal(src.ns[source_indices],names):
                raise ValueError('Saved/source M3ED frame manifests differ')
        else:
            # Saved frame names already define the admitted paired/IMU-covered
            # list. Avoid a second scan of bag metadata just to rediscover it.
            import yaml
            sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
            from _common import TYPESTORE
            src=Rosario.__new__(Rosario)
            src.folder=a.data_root/'rosario_v1/sequence_03';src.path=src.folder/'sequence03.bag';src.typestore=TYPESTORE
            k=yaml.safe_load((src.folder/'calibration03.yaml').read_text())
            def cam(c):return dict(model=c['camera_model'],distortion_model=c['distortion_model'],intrinsics=c['intrinsics'],distortion=c['distortion_coeffs'],resolution=c['resolution'])
            src.cal=dict(cam0=cam(k['cam0']),cam1=cam(k['cam1']),T_imu_cam0=np.linalg.inv(k['cam0']['T_cam_imu']).tolist(),T_imu_cam1=np.linalg.inv(k['cam1']['T_cam_imu']).tolist())
            src.g,src.mp=geometry(src.cal,1)
            src.ns=np.array([int(Path(str(x)).stem) for x in upstream['frame_file']]);source_indices=selected
        features={};chosen=set(selected[np.linspace(0,len(selected)-1,4,dtype=int)])
        for fi,img in zip(selected,src.images(source_indices)):
            features[int(fi)]=texture_maps(img)
            if fi in chosen:
                cv2.imwrite(str(a.out/f'frame_{fi:04}.png'),img)
                vis=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
                for uv,ne,nu in zip(upstream['uv'][fi],upstream['n_edge'][fi],upstream['n_used'][fi]):
                    x,y=np.rint(uv).astype(int)
                    color=(50,220,50) if nu>0 else (60,60,230) if ne>0 else (150,150,150)
                    cv2.circle(vis,(x,y),3,color,-1,cv2.LINE_AA)
                cv2.imwrite(str(a.out/f'points_{fi:04}.png'),vis)
            if len(features)%10==0:print('image',len(features),'/',len(selected),flush=True)
        if len(features)!=len(selected):raise ValueError('Missing source images')
        result={}
        for sel,z in dumps.items():
            summary,feat=describe(z,src.g['height'],src.g['width'],features)
            result[sel]=summary
            (a.out/f'point_features_{sel}.json').write_text(json.dumps(feat))
        result['_protocol']=dict(sampled_source_frames=len(features),source_path=str(src.path),
             proxy_warning='Brightness/texture regions are not semantic labels. Reconstructed Huber at retirement omits unrecorded BA depth/bounds validity and optimization history. Not a causal harm test.',
             no_gpu_import='torch' not in sys.modules)
        assert 'torch' not in sys.modules
        (a.out/'region_summary.json').write_text(json.dumps(result,indent=2))
        for sel in dumps:
            for region,vals in result[sel].items():
                for key,value in vals.items():
                    if isinstance(value,(int,float)) and value is not None:
                        task.get_logger().report_single_value(f'{sel}/{region}/{key}',value)
        print(json.dumps(result['upstream'],indent=2),flush=True)
        for f in a.out.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);task.close()
    except BaseException as exc:
        import traceback
        (a.out/'error.txt').write_text(traceback.format_exc())
        task.upload_artifact('error.txt',artifact_object=str(a.out/'error.txt'));task.flush(wait_for_uploads=True)
        tid=task.id;task.close();Task.get_task(task_id=tid).mark_failed(status_reason=str(exc)[:200],force=True)
        raise


if __name__=='__main__':main()
