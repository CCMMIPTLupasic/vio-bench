"""CPU export of one qualified native cache window to shared RGB-D tracker input."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np


def subset_queries(q,depth,points,start,M,max_points):
    q=np.asarray(q);T,H,W=depth.shape
    if q.ndim!=2 or q.shape[1]!=3 or not np.isfinite(q).all() or np.any(q[:,0]!=np.floor(q[:,0])):
        raise ValueError('Malformed native query cache')
    if np.any(q[:,0]<0) or np.any(q[:,0]>=T) or max_points<1:raise ValueError('Invalid source frame/point limit')
    keep=[];ids=[]
    for i,(frame,x,y) in enumerate(q):
        source=start+int(frame);slot=i%M;record=points[source]
        if np.max(np.abs(record['xy'][slot]-[x,y]))>1e-3:raise ValueError('Query pixels do not match source cache')
        if not record['valid'][slot] or not 0<=x<=W-1 or not 0<=y<=H-1:continue
        z=depth[int(frame),int(np.rint(y)),int(np.rint(x))]
        if np.isfinite(z) and z>0:keep.append(i);ids.append(source*M+slot)
    if not keep or len(set(ids))!=len(ids):raise ValueError('No unique common points with measured birth depth')
    select=np.linspace(0,len(keep)-1,min(len(keep),max_points),dtype=int)
    indices=np.array(keep,dtype=int)[select]
    return q[indices],np.array(ids,dtype=np.int64)[select],indices


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ['runtime-source','asl','capture','out']:ap.add_argument('--'+flag,required=True)
    ap.add_argument('--prediction-frame',type=int);ap.add_argument('--max-points',type=int,default=128);a=ap.parse_args()
    capture=Path(a.capture);out=Path(a.out)
    if out.exists() or out.with_suffix('.json').exists():raise ValueError('Export output must be new')
    meta=json.loads((capture/'track_cache/manifest.json').read_text());stats=json.loads((capture/'run_stats.json').read_text())
    source=Path(a.runtime_source).resolve();sys.path.insert(0,str(source))
    from rgbd_inputs import RGBDSequence,selected_rows
    kwargs={k:v for k,v in meta['rgbd'].items() if k in ('z_min','z_max','sigma_abs_m','sigma_rel','max_dt_ms','missing_policy',
        'edge_relative','max_precision','noise_model','sigma_disp_px')}
    sequence=RGBDSequence(a.asl,**kwargs)
    for name,digest in meta['data'].items():
        if sha(Path(a.asl)/name)!=digest:raise ValueError('ASL does not match cache identity: '+name)
    rows=selected_rows(sequence.rows,meta['stride'],meta['t_max'],meta['max_frames'])
    trajectory=np.loadtxt(capture/'traj_tum.txt',ndmin=2)
    # Refuse guessing data-row indices if a runtime culled/reindexed poses.
    if len(trajectory)!=len(rows) or not np.allclose(trajectory[:,0],np.array([r[0] for r in rows])/1e9,rtol=0,atol=2e-6):
        raise ValueError('Native pose indices do not map to the selected ASL prefix; explicit timestamp mapping required')
    files=sorted((capture/'track_cache').glob('frame_*.npz'));selected=None
    for path in files:
        fid=int(path.stem.split('_')[-1])
        if a.prediction_frame is not None and fid!=a.prediction_frame:continue
        with np.load(path,allow_pickle=False) as z:
            T=z['tracks'].shape[1]
            if a.prediction_frame is None and T!=meta['window']:continue
            selected=(path,fid,T,z['queries'][0].copy(),z['tracks'][0].copy(),z['visibility'][0].copy());break
    if selected is None:raise ValueError('No requested/full tracking window; increase the capture prefix')
    path,fid,T,q,ct3_uv,ct3_vis=selected;start=fid-T
    if start<0 or fid>len(rows):raise ValueError('Tracking window outside selected ASL input')
    import cv2
    video=[];depth=[]
    for stamp,image in rows[start:fid]:
        rho,precision=sequence.load(stamp,image);z=np.zeros_like(rho);np.divide(1.,rho,out=z,where=(rho>0)&(precision>0));depth.append(z)
        image_path=Path(a.asl)/'mav0/cam0/data'/image
        if stats['image_channels']=='gray':
            gray=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE);rgb=np.repeat(gray[:,:,None],3,axis=-1)
        else:rgb=cv2.cvtColor(cv2.imread(str(image_path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        video.append(rgb)
    depth=np.stack(depth);point_records={}
    for index in np.unique(start+q[:,0].astype(int)):
        with np.load(capture/'query_points'/f'frame_{index:06d}.npz',allow_pickle=False) as z:point_records[index]={k:z[k] for k in ('xy','valid')}
    queries,ids,indices=subset_queries(q,depth,point_records,start,meta['patches'],a.max_points)
    intr=sequence.intrinsics;K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]])
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,video=np.stack(video),depth_z_m=depth,intrinsics=K,queries=queries,point_ids=ids,
        timestamps_s=np.array([r[0] for r in rows[start:fid]])/1e9,depth_convention=np.array('optical_z_m'),
        image_geometry=np.array('rectified_pinhole'),ct3_reference_uv=ct3_uv[:,indices],ct3_reference_visibility=ct3_vis[:,indices])
    out.with_suffix('.json').write_text(json.dumps(dict(schema=1,prediction_frame=fid,start_frame=start,frames=T,
        original_queries=len(q),selected_queries=len(queries),point_ids=ids.tolist(),source_cache_sha256=sha(path),
        input_manifest_sha256=sha(sequence.manifest_path),output_sha256=sha(out),source_points='common native queries with measured source depth',
        scope='raw tracker comparison subset; native confidence BA keeps its original full query set',GPU_jobs=0),indent=2)+'\n')


if __name__=='__main__':main()
