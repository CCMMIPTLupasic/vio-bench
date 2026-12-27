"""Opt-in tracking/query adapters. Default LEAP execution does not use these hooks.

Image and query coordinates are in original rectified pixels. The official
CoTracker predictor performs its own resize. Missing covariance/dynamics stays
missing, not a fabricated confidence. Caches contain measurements, never GT.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_identity(asl):
    p=Path(asl)
    names=['intrinsics.yaml','mav0/cam0/data.csv']
    if (p/'depth-manifest.json').exists():names.append('depth-manifest.json')
    return {name:file_sha(p/name) for name in names}


def superpoint_grayscale(channels, image_channels='gray'):
    """SP consumes gray even when the tracker consumes actual RGB, never R alone."""
    if image_channels == 'gray':
        return channels[0].astype(np.float32) / 255.
    if image_channels != 'rgb' or channels.ndim != 3 or channels.shape[0] != 3:
        raise ValueError('Expected CHW RGB or repeated grayscale')
    import cv2
    return cv2.cvtColor(np.moveaxis(channels, 0, -1).astype(np.float32), cv2.COLOR_RGB2GRAY) / 255.


def balanced_points(points,count,width,height,border=20):
    """Round-robin among occupied cells; empty cells never require a query.

    Fixed backend slots are padded only as explicitly invalid slots. The tracker
    does not receive these dummy queries; their BA weights remain zero.
    """
    points=np.asarray(points,dtype=np.float32).reshape(-1,3)
    keep=np.isfinite(points).all(1)&(points[:,0]>=border)&(points[:,0]<width-border)&(points[:,1]>=border)&(points[:,1]<height-border)
    points=points[keep]
    # Stable tie-breaking makes extraction independent of Python hash ordering.
    order=np.argsort(-points[:,2],kind='stable');points=points[order]
    g=int(round(np.sqrt(count)));buckets={}
    for k,(x,y,score) in enumerate(points):
        cell=(min(int(x*g/width),g-1),min(int(y*g/height),g-1))
        buckets.setdefault(cell,[]).append(k)
    picked=[];level=0
    while len(picked)<count:
        eligible=[ids[level] for ids in buckets.values() if len(ids)>level]
        if not eligible:break
        eligible.sort(key=lambda i:(-float(points[i,2]),i))
        picked.extend(eligible[:count-len(picked)]);level+=1
    n=len(picked);xy=np.tile([width/2,height/2],(count,1)).astype(np.float32)
    valid=np.zeros(count,dtype=bool);scores=np.zeros(count,dtype=np.float32)
    if n:xy[:n]=points[picked,:2];scores[:n]=points[picked,2];valid[:n]=True
    return xy,valid,scores


def neutralize_padding_depths(depths,valid,torch,fallback=None):
    """Keep upstream's lower median equal to that of real query slots only."""
    good=valid[...,None,None].expand_as(depths)
    if bool(good.all()):return fallback
    usable=good&torch.isfinite(depths)&(depths>0)
    median=torch.median(depths[usable]) if bool(usable.any()) else (fallback if fallback is not None else torch.tensor(1.,device=depths.device))
    depths[~good]=median
    return median.detach().clone()


class MeasurementCache:
    def __init__(self,path,identity,write=False,allow_depth_noise_change=False):
        self.path=Path(path);self.write_mode=write
        meta=self.path/'manifest.json'
        if write:
            self.path.mkdir(parents=True,exist_ok=True)
            if meta.exists() and json.loads(meta.read_text())!=identity:raise ValueError('Cache identity mismatch')
            meta.write_text(json.dumps(identity,indent=2,sort_keys=True))
        else:
            saved=json.loads(meta.read_text()) if meta.exists() else None
            if saved!=identity:
                def visual(value):
                    import copy
                    value=copy.deepcopy(value)
                    if isinstance(value,dict) and isinstance(value.get('rgbd'),dict):
                        for key in ('noise_model','sigma_disp_px','stereo_fb'):
                            value['rgbd'].pop(key,None)
                    return value
                # Only this declared linear -> disparity ablation may reuse raw
                # visual measurements. Image/depth hashes, gates and all other
                # settings remain strict. Never rewrite source cache metadata.
                if not (allow_depth_noise_change and saved is not None
                        and saved.get('rgbd',{}).get('noise_model','linear')=='linear'
                        and identity.get('rgbd',{}).get('noise_model')=='disparity'
                        and visual(saved)==visual(identity)):
                    raise ValueError('Cache dataset/config identity mismatch')

    def save(self,frame,**arrays):
        if not self.write_mode:raise ValueError('Read-only cache')
        target=self.path/f'frame_{frame:06d}.npz';temp=target.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(target)

    def load(self,frame):
        with np.load(self.path/f'frame_{frame:06d}.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}


def install_tracker(LV,args,torch):
    """Install before constructing LEAPVO; returns common cache identity."""
    identity=dict(schema=1,data=dataset_identity(args.asl),stride=args.stride,patches=args.patches,
                  max_frames=args.max_frames,t_max=args.t_max,window=12,kf_stride=2,seed=args.seed,
                  initial_depth_seed=args.initial_depth_seed)
    if getattr(args, 'rgbd_identity', None) is not None:
        identity['rgbd'] = args.rgbd_identity
    if getattr(args, 'image_channels', 'gray') != 'gray':
        identity['image_channels'] = args.image_channels
    if args.tracker=='leap':return identity

    def load_weights(slam):
        if args.tracker=='cotracker3':
            import sys
            sys.path.insert(0,args.cotracker)
            from cotracker.predictor import CoTrackerPredictor
            slam.network=CoTrackerPredictor(checkpoint=args.cotracker_weights,offline=True,v2=False).to('cuda').eval()
        else:
            class CachedNetwork:
                def forward(self,*a,**kw):raise RuntimeError('Cached tracker must not execute a model')
            slam.network=CachedNetwork()

    from confidence_depth import requested, track_cache_identity, predict_with_confidence
    capture_confidence = requested(args)

    def compute_tracks(slam,video,queries):
        B,T,_,H,W=video.shape
        if B!=1:raise ValueError('Only batch size 1 is supported')
        fid=int(slam.n)
        slam.frontend_prediction_frame=fid
        stats=slam.frontend_stats
        q=queries.detach().cpu().numpy()
        if args.tracker=='cached':
            cache=slam.frontend_track_input.load(fid)
            if cache['queries'].shape!=q.shape or not np.array_equal(cache['queries'],q):raise ValueError(f'Cached query mismatch at frame {fid}')
            tracks=torch.as_tensor(cache['tracks'],device=video.device,dtype=torch.float32)
            vis=torch.as_tensor(cache['visibility'],device=video.device,dtype=torch.float32)
            confidence=None
            if capture_confidence:
                if 'confidence' not in cache:
                    raise ValueError('Cache has no raw CT3 confidence; binary visibility cannot replace it')
                confidence=torch.as_tensor(cache['confidence'],device=video.device,dtype=torch.float32)
            stats['cache_reads']+=1
        else:
            start=slam.n-len(slam.local_window)
            source=start+queries[0,:,0].long();slot=torch.arange(queries.shape[1],device=video.device)%slam.M
            valid=slam.frontend_query_valid[source,slot]
            tracks=torch.zeros((1,T,queries.shape[1],2),device=video.device,dtype=torch.float32)
            vis=torch.zeros((1,T,queries.shape[1]),device=video.device,dtype=torch.float32)
            confidence=torch.full_like(vis,float('nan')) if capture_confidence else None
            if valid.any():
                with torch.inference_mode():
                    if capture_confidence:
                        xy,v,c=predict_with_confidence(slam.network,video.float(),queries[:,valid],bool(slam.cfg.slam.backward_tracking))
                    else:
                        xy,v=slam.network(video=video.float(),queries=queries[:,valid],backward_tracking=bool(slam.cfg.slam.backward_tracking))
                tracks[:,:,valid]=xy.float();vis[:,:,valid]=v.float()
                if capture_confidence:confidence[:,:,valid]=c.float()
                stats['model_query_count_sum']+=int(valid.sum())
                stats['support_query_count_sum']+=int(slam.network.support_grid_size**2)
            stats['tracker_calls']+=1
            if slam.frontend_track_output is not None:
                arrays=dict(queries=q,tracks=tracks.detach().cpu().numpy(),visibility=vis.detach().cpu().numpy())
                if capture_confidence:arrays['confidence']=confidence.detach().cpu().numpy()
                slam.frontend_track_output.save(fid,**arrays)
        if capture_confidence and (confidence is None or confidence.shape!=vis.shape):
            raise ValueError('Raw confidence does not match the cached track shape')
        if not torch.isfinite(tracks).all():raise ValueError('Nonfinite frontend tracks')
        if tracks.shape!=(1,T,queries.shape[1],2) or vis.shape!=(1,T,queries.shape[1]):raise ValueError('Invalid tracker output shape')
        gyro_filter=getattr(slam,'gyro_track_filter',None)
        if gyro_filter is not None:
            # Raw cache was written above. Derived weights never alter image
            # measurements or turn an IMU prediction into a visual observation.
            start=slam.n-len(slam.local_window)
            source=start+queries[0,:,0].long();slot=torch.arange(queries.shape[1],device=video.device)%slam.M
            gyro_filter.update(q,tracks.detach().cpu().numpy(),vis.detach().cpu().numpy(),
                start=start,prediction=fid,query_valid=slam.frontend_query_valid[source,slot].detach().cpu().numpy())
        refiner=getattr(slam,'image_track_refiner',None)
        if refiner is not None and capture_confidence:
            raise ValueError('Confidence with image-refined coordinates is not qualified')
        if refiner is not None:
            # Raw inference/cache was recorded above. Feed the image-confirmed
            # measurement through the normal common filters and BA lifecycle.
            tracks=refiner.refine_tracks(slam,queries,tracks,vis)
        # No fabricated var_e or dynamic_e. Common postfilter uses visibility,
        # boundaries, track length, robust BA and map reprojection filtering.
        if capture_confidence:
            start=slam.n-len(slam.local_window)
            source=start+queries[0,:,0].long()
            slot=torch.arange(queries.shape[1],device=video.device)%slam.M
            valid=slam.frontend_query_valid[source,slot]
            points=(source*slam.M+slot)[valid].detach().cpu().numpy()
            # LEAP repeats its last real image to fill the model window at startup.
            # Keep full network/cache tensors; only real observations have physical frame IDs.
            real_T=min(T,len(slam.local_window))
            slam.track_confidence.record(points,np.arange(start,start+real_T,dtype=np.int64),
                tracks[0,:real_T,valid].detach().cpu().numpy(),confidence[0,:real_T,valid].detach().cpu().numpy(),prediction=fid)
        return tracks,vis,{}

    LV.LEAPVO.load_weights=load_weights
    LV.LEAPVO._compute_sparse_tracks=compute_tracks
    return identity


def install_queries(slam,args,LV,torch,identity):
    if slam.S!=identity['window'] or slam.kf_stride!=identity['kf_stride']:raise ValueError('Unsupported cache window configuration')
    slam.frontend_stats=dict(tracker=args.tracker,track_filter=args.track_filter,detector_s=0.,tracker_calls=0,
        model_query_count_sum=0,support_query_count_sum=0,cache_reads=0,valid_query_slots=0,total_query_slots=0)
    slam.frontend_query_valid=torch.ones((slam.N,slam.M),device='cuda',dtype=torch.bool)
    from confidence_depth import track_cache_identity
    track_identity=track_cache_identity(identity,args)
    noise_ablation=getattr(args,'cache_noise_ablation',False)
    point_in=MeasurementCache(args.points_in,identity,allow_depth_noise_change=noise_ablation) if args.points_in else None
    point_out=MeasurementCache(Path(args.out)/'query_points',identity,True) if args.save_front_cache else None
    slam.frontend_track_input=MeasurementCache(args.cache_in,track_identity,allow_depth_noise_change=noise_ablation) if args.tracker=='cached' else None
    if noise_ablation:
        (Path(args.out)/'cache_noise_ablation.json').write_text(json.dumps(dict(
            requested_identity=identity, source_queries=json.loads((Path(args.points_in)/'manifest.json').read_text()),
            source_tracks=json.loads((Path(args.cache_in)/'manifest.json').read_text()),
            allowed_difference=['rgbd.noise_model','rgbd.sigma_disp_px','rgbd.stereo_fb'],
            raw_queries_verified_each_prediction=True),indent=2))
    slam.frontend_track_output=MeasurementCache(Path(args.out)/'track_cache',track_identity,True) if args.save_front_cache and args.tracker=='cotracker3' else None
    detector=None
    if args.select=='superpoint':
        path=Path(args.superpoint)/'demo_superpoint.py'
        spec=importlib.util.spec_from_file_location('vio_bench_official_superpoint',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        detector=module.SuperPointFrontend(weights_path=args.superpoint_weights,nms_dist=4,conf_thresh=.015,nn_thresh=.7,cuda=True)
    original=slam.generate_patches

    def generate(image):
        frame=int(slam.n);valid=np.ones(slam.M,dtype=bool);scores=np.zeros(slam.M,np.float32)
        if point_in is not None:
            record=point_in.load(frame);xy=record['xy'];valid=record['valid'];scores=record['scores']
        elif detector is not None:
            t0=time.perf_counter()
            gray=superpoint_grayscale(image.detach().cpu().numpy(), getattr(args, 'image_channels', 'gray'))
            with torch.inference_mode():points,_,_=detector.run(gray)
            xy,valid,scores=balanced_points(points.T,slam.M,slam.wd,slam.ht)
            slam.frontend_stats['detector_s']+=time.perf_counter()-t0
        else:
            patches,clr=original(image);xy=patches[0,:,:2,0,0].detach().cpu().numpy()
        if xy.shape!=(slam.M,2) or valid.shape!=(slam.M,) or not np.isfinite(xy).all():raise ValueError('Invalid source query contract')
        if np.any((xy[:,0]<0)|(xy[:,0]>=slam.wd)|(xy[:,1]<0)|(xy[:,1]>=slam.ht)):raise ValueError('Source query outside image')
        slam.frontend_query_valid[frame]=torch.as_tensor(valid,device='cuda')
        # Upstream initializes unknown new depths with a median of the previous
        # three frames. Padding must not influence this median either. Adding
        # copies of the valid lower median leaves torch.median unchanged.
        if slam.is_initialized and frame>=3:
            past=slam.patches_[frame-3:frame,:,2]
            slam.frontend_valid_median=neutralize_padding_depths(past,slam.frontend_query_valid[frame-3:frame],torch,getattr(slam,'frontend_valid_median',None))
        slam.frontend_stats['valid_query_slots']+=int(valid.sum());slam.frontend_stats['total_query_slots']+=len(valid)
        if point_out is not None:point_out.save(frame,xy=xy,valid=valid,scores=scores)
        if point_in is not None or detector is not None:
            coords=torch.as_tensor(xy,device='cuda',dtype=torch.float32).unsqueeze(0)
            grid,_=LV.coords_grid_with_index(torch.ones(1,1,slam.ht,slam.wd,device='cuda'),device=slam.poses_.device)
            patches=LV.altcorr.patchify(grid[0],coords,slam.P//2).view(1,-1,3,slam.P,slam.P)
            clr=LV.altcorr.patchify(image.unsqueeze(0).float(),coords+.5,0).view(1,-1,3)
        return patches,clr

    slam.generate_patches=generate
    if args.tracker=='leap':
        original_predict=slam.predict_target
        def predict():
            slam.frontend_prediction_frame=int(slam.n)
            return original_predict()
        slam.predict_target=predict
