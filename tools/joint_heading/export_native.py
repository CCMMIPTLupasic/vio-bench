"""Export qualified native caches to raw-factor CPU packets, without inference."""
import argparse,json,sys
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]));__package__='tools.joint_heading'
import numpy as np
from scipy.spatial.transform import Rotation
from .packet import save_packet,transform
from .replay import sha


def validate_calibration(stats,trajectory_frame,Tbc,intrinsics):
    expected={'camera':'camera','body':'imu'}[trajectory_frame]
    if stats.get('output_frame')!=expected:raise ValueError('Capture output frame differs from declared trajectory frame')
    if intrinsics.get('T_imu_rect') is not None:
        declared=transform(intrinsics['T_imu_rect'],'dataset extrinsics')
        if not np.allclose(Tbc,declared,rtol=0,atol=1e-6):raise ValueError('IMU sidecar and registered camera extrinsics differ')


def trim_unobserved_ends(observations,first,end,poses):
    """Remove empty camera ends without changing point anchors or IDs."""
    low=int(observations['obs_frame'].min());high=int(observations['obs_frame'].max())+1
    if high-low<2:raise ValueError('No supported multi-frame seed span')
    result=dict(observations,obs_frame=observations['obs_frame']-low)
    return result,first+low,first+high,poses[low:high]


def seed_span(times,trajectory,max_frames,Tbc,trajectory_frame,*,start_frame=0):
    if trajectory_frame not in ('camera','body'):raise ValueError('Explicit trajectory frame required')
    times=np.asarray(times);trajectory=np.asarray(trajectory)
    if type(start_frame) is not int or not 0<=start_frame<len(times):raise ValueError('Valid explicit seed start frame required')
    if trajectory.ndim!=2 or trajectory.shape[1]!=8 or not np.isfinite(trajectory).all() or not (np.diff(trajectory[:,0])>0).all():raise ValueError('Invalid native TUM seed')
    mapping={}
    for row in trajectory:
        pos=int(np.searchsorted(times,row[0]));candidates=[i for i in [pos-1,pos] if 0<=i<len(times)]
        index=min(candidates,key=lambda i:abs(times[i]-row[0]))
        if abs(times[index]-row[0])>2e-6 or index in mapping:raise ValueError('Native seed timestamp does not map uniquely to selected ASL rows')
        T=np.eye(4);T[:3,:3]=Rotation.from_quat(row[4:]).as_matrix();T[:3,3]=row[1:4]
        if trajectory_frame=='body':T=T@Tbc
        mapping[index]=T
    keys=sorted(k for k in mapping if k>=start_frame);runs=[]
    for key in keys:
        if not runs or key!=runs[-1][-1]+1:runs.append([key])
        else:runs[-1].append(key)
    runs=[r for r in runs if len(r)>=2]
    if not runs:raise ValueError('No contiguous seed span; no interpolation is permitted')
    # First qualified contiguous interval, bounded explicitly, not GT-selected.
    indices=runs[0][:max_frames]
    if start_frame and indices[0]!=start_frame:raise ValueError('Requested seed start has no contiguous support')
    return indices[0],indices[-1]+1,np.array([mapping[i] for i in indices])


def collect_observations(capture,times,first,end,patches,sample_depth,allow_nominal,*,latest_at_window_end=False):
    capture=Path(capture);times=np.asarray(times);records={};point_cache={};missing_confidence=0;outside_source=0
    def add(frame,pid,xy,query,available,confidence):
        rho,precision=sample_depth(frame,xy)
        if not np.isfinite([rho,precision]).all() or rho<=0 or precision<=0:rho=precision=0.
        row=(frame-first,pid,np.asarray(xy,float),rho,precision,query,float(available),float(confidence))
        key=(frame,pid);previous=records.get(key)
        if previous is not None:
            if (available>previous[6]+1e-9 and not latest_at_window_end) or (available<previous[6]-1e-9 and latest_at_window_end):return
            if abs(available-previous[6])<=1e-9:
                if not np.allclose(row[2],previous[2],atol=1e-4,rtol=0) or not np.allclose(row[7],previous[7],equal_nan=True):raise ValueError('Conflicting same-availability observation')
                return
        records[key]=row
    for path in sorted((capture/'track_cache').glob('frame_*.npz')):
        fid=int(path.stem.split('_')[-1])
        if latest_at_window_end and (fid>end or fid<=first):continue
        with np.load(path,allow_pickle=False) as z:
            tracks=z['tracks'];queries=z['queries'];visible=z['visibility']
            if tracks.ndim!=4 or tracks.shape[0]!=1 or tracks.shape[-1]!=2 or queries.shape!=(1,tracks.shape[2],3) or visible.shape!=tracks.shape[:3]:raise ValueError('Unqualified native cache shape')
            T,N=tracks.shape[1:3];start=fid-T
            if start<0 or fid>len(times):raise ValueError('Cache prediction outside selected ASL rows')
            if not np.isin(visible,[0,1]).all():raise ValueError('Expected native binary visibility, not fabricated confidence')
            confidence=z['confidence'] if 'confidence' in z else None
            if confidence is None and not allow_nominal:raise ValueError('Raw confidence missing from native cache')
            if confidence is not None and confidence.shape!=visible.shape:raise ValueError('Confidence/cache shape mismatch')
            if not np.isfinite(queries).all() or np.any(queries[0,:,0]!=np.floor(queries[0,:,0])):raise ValueError('Invalid source query frames')
            for i,q in enumerate(queries[0]):
                source=start+int(q[0]);slot=i%patches
                if not start<=source<fid:raise ValueError('Query outside prediction window')
                if not first<=source<end:outside_source+=1;continue
                if source not in point_cache:
                    with np.load(capture/'query_points'/f'frame_{source:06d}.npz',allow_pickle=False) as a:point_cache[source]={k:a[k].copy() for k in ('xy','valid')}
                record=point_cache[source]
                if slot>=len(record['valid']) or not record['valid'][slot]:continue
                if not np.allclose(record['xy'][slot],q[1:],atol=1e-3,rtol=0):raise ValueError('Query/source cache mismatch')
                pid=source*patches+slot
                add(source,pid,q[1:],True,times[source],np.nan)
                for local in range(T):
                    frame=start+local
                    if frame<=source or not first<=frame<end or not visible[0,local,i]:continue
                    xy=tracks[0,local,i]
                    if not np.isfinite(xy).all():raise ValueError('Nonfinite visible track')
                    c=np.nan if confidence is None else float(confidence[0,local,i])
                    if confidence is None:missing_confidence+=1
                    add(frame,pid,xy,False,times[fid-1],c)
    rows=[records[k] for k in sorted(records)]
    if not rows:raise ValueError('No source/target tracks on the qualified seed interval')
    target_ids={r[1] for r in rows if not r[5]};rows=[r for r in rows if r[1] in target_ids]
    if not rows:raise ValueError('No target observations; source points were not reanchored')
    arrays=dict(obs_frame=np.array([r[0] for r in rows],int),point_ids=np.array([r[1] for r in rows],np.int64),uv=np.array([r[2] for r in rows]),rho=np.array([r[3] for r in rows]),rho_precision=np.array([r[4] for r in rows]),is_query=np.array([r[5] for r in rows]),available_after_s=np.array([r[6] for r in rows]),confidence=np.array([r[7] for r in rows]))
    return arrays,dict(raw_missing_confidence_events=missing_confidence,source_outside_seed_span_events=outside_source,point_ids_preserved=True,no_birth_depth_gate=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-source','asl','capture','imu-config','imu-csv','out'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--trajectory-frame',choices=('camera','body'),required=True)
    ap.add_argument('--imu-timestamp-unit',choices=('s','ns'),required=True)
    ap.add_argument('--up-world',type=float,nargs=3,required=True);ap.add_argument('--max-frames',type=int,default=96)
    ap.add_argument('--start-frame',type=int,default=0)
    ap.add_argument('--latest-at-window-end',action='store_true',help='Use latest revision available within this fixed window; default keeps earliest observation')
    ap.add_argument('--allow-nominal-confidence',action='store_true');a=ap.parse_args()
    if not 2<=a.max_frames<=256:raise ValueError('Explicit bounded max-frames required')
    source=Path(a.runtime_source).resolve();sys.path.insert(0,str(source))
    from rgbd_inputs import RGBDSequence,selected_rows
    capture=Path(a.capture);meta=json.loads((capture/'track_cache/manifest.json').read_text());cal=json.loads(Path(a.imu_config).read_text())
    Tbc=transform(cal['T_imu_cam'],'camera/IMU extrinsics')
    kwargs={k:v for k,v in meta['rgbd'].items() if k in ('z_min','z_max','sigma_abs_m','sigma_rel','max_dt_ms','missing_policy','edge_relative','max_precision','noise_model','sigma_disp_px')}
    sequence=RGBDSequence(a.asl,**kwargs)
    validate_calibration(json.loads((capture/'run_stats.json').read_text()),a.trajectory_frame,Tbc,sequence.intrinsics)
    for name,digest in meta['data'].items():
        if sha(Path(a.asl)/name)!=digest:raise ValueError('ASL/cache identity mismatch: '+name)
    rows=selected_rows(sequence.rows,meta['stride'],meta['t_max'],meta['max_frames']);times=np.array([r[0] for r in rows])*1e-9
    trajectory=np.loadtxt(capture/'traj_tum.txt',ndmin=2)
    first,end,T=seed_span(times,trajectory,a.max_frames,Tbc,a.trajectory_frame,start_frame=a.start_frame)
    maps={}
    def sample(frame,xy):
        if frame not in maps:maps[frame]=sequence.load(*rows[frame])
        rho,precision=maps[frame];x,y=np.rint(xy).astype(int)
        if not (0<=y<rho.shape[0] and 0<=x<rho.shape[1]):return 0.,0.
        return float(rho[y,x]),float(precision[y,x])
    observations,stats=collect_observations(capture,times,first,end,meta['patches'],sample,a.allow_nominal_confidence,latest_at_window_end=a.latest_at_window_end)
    observations,first,end,T=trim_unobserved_ends(observations,first,end,T)
    imu=np.loadtxt(a.imu_csv,delimiter=',',ndmin=2)
    intr=sequence.intrinsics;K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]])
    forward=Tbc[:3,:3]@np.array([0.,0.,1.]);forward/=np.linalg.norm(forward)
    metadata=dict(schema='vio-bench.joint-heading.v1',pose_frame='camera',T_body_camera=Tbc.tolist(),up_world=a.up_world,forward_body=forward.tolist(),seed_provenance='native final visual trajectory, explicitly mapped camera/body and contiguous timestamps; may encode later BA',confidence_provenance='raw native confidence; explicit missing fallback enabled' if a.allow_nominal_confidence else 'raw native CoTracker3 confidence',end_to_end_causal=False,seed_span_first=first,seed_span_end=end,export_stats=stats,depth_source='original registered inverse-depth provider; no completion',depth_gradient_available=False,
        source_hashes={k:sha(p) for k,p in [('cache_manifest',capture/'track_cache/manifest.json'),('capture_stats',capture/'run_stats.json'),('visual_seed',capture/'traj_tum.txt'),('imu_config',a.imu_config),('imu_csv',a.imu_csv)]})
    arrays=dict(observations,timestamps_s=times[first:end],intrinsics=K,seed_Twc=T,gyro_timestamps_s=imu[:,0]*(1e-9 if a.imu_timestamp_unit=='ns' else 1.),gyro_omega_rad_s=imu[:,1:4])
    metadata.update(seed_available_after_s=float(trajectory[-1,0]),observation_revision='latest_at_window_end' if a.latest_at_window_end else 'earliest')
    save_packet(a.out,arrays,metadata);print(json.dumps(dict(output=a.out,frames=end-first,observations=len(observations['uv']),**stats),indent=2))


if __name__=='__main__':main()
