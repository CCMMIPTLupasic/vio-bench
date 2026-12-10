"""Image-only CPU audit of a saved RGB-D window and immutable raw tracker UV."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from coordinate_image import image_evidence,load_config
from coordinate_factor import ImageHistory,select_candidate
from coordinate_runtime import clean_json
from temporal import temporal_report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('input','config','out'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--tracks',help='Raw tracker output NPZ; otherwise use embedded ct3_reference_uv')
    ap.add_argument('--min-visibility',type=float,default=.5)
    ap.add_argument('--permutations',type=int,default=200)
    args=ap.parse_args();out=Path(args.out)
    if out.exists():raise ValueError('Audit output must be new')
    if not np.isfinite(args.min_visibility) or not 0<=args.min_visibility<=1:raise ValueError('Visibility threshold must be in[0,1]')
    config=load_config(args.config)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rgbd_trackers'))
    from contract import validate
    with np.load(args.input,allow_pickle=False) as z:
        data=validate(z)
        embedded={k:z[k].copy() for k in ('ct3_reference_uv','ct3_reference_visibility') if k in z}
    T,H,W,_=data['video'].shape;N=len(data['queries'])
    visibility=None;label='embedded CT3 window'
    if args.tracks:
        with np.load(args.tracks,allow_pickle=False) as z:
            for name in ('point_ids','queries','timestamps_s'):
                if name not in z or not np.array_equal(z[name],data[name]):raise ValueError('Raw tracker/input identity mismatch: '+name)
            tracks=z['uv'].copy()
            if 'visibility' in z:visibility=z['visibility'].copy()
        label='external raw tracker; not assumed to be CT3'
    else:
        if 'ct3_reference_uv' not in embedded:raise ValueError('No saved reference UV; provide --tracks')
        tracks=embedded['ct3_reference_uv'];visibility=embedded.get('ct3_reference_visibility')
    if tracks.shape!=(T,N,2):raise ValueError('Tracker UV shape mismatch')
    if visibility is not None and (visibility.shape!=(T,N) or not np.isfinite(visibility).all()):raise ValueError('Visibility shape/value mismatch')
    gray=np.stack([cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) for image in data['video']])
    history=ImageHistory(config);rows=[];processed={}
    for target in range(T):
        processed[target]=0
        for index,(source,x,y) in enumerate(data['queries']):
            source=int(source);point=int(data['point_ids'][index]);raw=tracks[target,index]
            if target<=source:continue
            row=dict(point=point,source=source,target=target,prediction=target+1,
                raw=raw.copy(),image_xy=np.full(2,np.nan),xy=raw.copy(),accepted=False,reason='not_visible')
            if (np.isfinite(raw).all() and (visibility is None or visibility[target,index]>=args.min_visibility)):
                if processed[target]>=config.max_observations:row['reason']='observation_budget'
                else:
                    processed[target]+=1
                    evidence=image_evidence(gray[source],gray[target],np.array([x,y]),raw,config)
                    prior=history.predict(point,target,recorded_at=target+1)
                    result=select_candidate(evidence,raw,np.zeros(2),config,prior=prior)
                    row.update(result,image_xy=evidence.image_xy.copy())
                    if evidence.usable:history.observe(point,target,evidence.image_xy-raw,recorded_at=target+1)
            rows.append(row)
    temporal=temporal_report(rows,permutations=args.permutations)
    arrays={name:np.asarray([row[key] for row in rows]) for name,key in
        [('point_ids','point'),('source_frames','source'),('target_frames','target'),('prediction_frames','prediction'),
         ('raw_xy','raw'),('image_xy','image_xy'),('corrected_xy','xy'),('accepted','accepted'),('reasons','reason')]}
    for key in ('raw_xy','image_xy','corrected_xy'):arrays[key]=arrays[key].reshape(-1,2)
    arrays['schema']=np.array('vio-bench.coordinate.v1')
    summary=dict(schema=1,GPU_jobs=0,frames=T,queries=N,observations=len(rows),
        accepted=sum(row['accepted'] for row in rows),reasons=dict(Counter(row['reason'] for row in rows)),
        reference=label,visibility_available=visibility is not None,
        input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        tracks_sha256=hashlib.sha256(Path(args.tracks).read_bytes()).hexdigest() if args.tracks else None,
        scope='Image-only audit; zero geometric weight, no depth/pose optimization or native VIO accuracy',
        code_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ('audit.py','coordinate_image.py','coordinate_factor.py','coordinate_runtime.py','temporal.py')},
        external_track_binding='IDs/queries/timestamps; adjacent receipt is not verified by this CLI',
        temporal=temporal)
    out.mkdir(parents=True)
    np.savez_compressed(out/'observations.npz',**arrays)
    (out/'summary.json').write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False)+'\n')
    (out/'observations.json').write_text(json.dumps(clean_json(rows),indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:summary[k] for k in ('observations','accepted','GPU_jobs','reference')},indent=2))


if __name__=='__main__':main()
