"""CPU image factor at the native tensor boundary; no CUDA/model startup here."""
from collections import Counter, OrderedDict
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from coordinate_image import Config, image_evidence, load_config
from coordinate_factor import ImageHistory, select_candidate


def clean_json(value):
    if isinstance(value, np.ndarray):return clean_json(value.tolist())
    if isinstance(value, np.generic):return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):return None
    if isinstance(value, dict):return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):return [clean_json(v) for v in value]
    return value


class CoordinateRuntime:
    def __init__(self, loader, depth, config=Config(), *, out=None, confidence_bank=None, depth_gate=None):
        self.loader=loader;self.depth=depth;self.config=config
        self.out=Path(out) if out else None
        self.confidence_bank=confidence_bank;self.depth_gate=depth_gate
        self.index_guard=None
        self.images=OrderedDict();self.charts=OrderedDict();self.history=ImageHistory(config)
        self.prediction=None;self.processed=set();self.last={};self.audit={}
        self.summary=dict(schema=1,blocks=0,structure_only_skipped=0,observation_requests=0,
            image_attempts=0,image_supported=0,observation_budget_skipped=0,
            raw_targets_mutated=False,source_bearing_corrected=False,
            method='finite image-supported coordinate block / current visual IRLS',
            confidence_semantics='original CT3 track score; corrected XY explicitly associated, not calibrated posterior',
            history_semantics='past first-admitted image-only offsets; no fitted geometric residuals',config=asdict(config))

    def _begin(self, frame):
        if self.prediction is not None and frame < self.prediction:
            raise ValueError('Prediction frames must not go backwards')
        if frame != self.prediction:
            self.prediction=frame;self.processed=set();self.last={};self.audit={}

    def image(self, frame):
        if frame not in self.images:
            image=np.asarray(self.loader(int(frame)))
            if image.ndim!=2 or image.dtype!=np.uint8:
                raise ValueError('Coordinate image loader must return grayscale uint8')
            self.images[frame]=image.copy()
        self.images.move_to_end(frame)
        while len(self.images)>self.config.image_cache_frames:self.images.popitem(last=False)
        return self.images[frame]

    def _depth_multiplier(self, point, target, raw, frame, birth_weight):
        gate=self.depth_gate
        if gate is None:return 1.
        if gate.scope=='missing-birth' and np.isfinite(birth_weight) and birth_weight>0:return 1.
        record=self.confidence_bank.frames.get(int(target),{}).get(int(point)) if self.confidence_bank is not None else None
        if (record is None or record[2]>frame or np.max(np.abs(record[0]-raw))>1e-3):return 0.
        score=record[1]
        if not np.isfinite(score) or not 0<=score<=1 or score<gate.threshold:return 0.
        return float(score**gate.power) if gate.mode=='soft' else 1.

    def correct(self, anchor, raw, projection, weights, *, source, target, point, frame,
                predicted_rho=None, birth_weight=0.,depth_extra_multiplier=1.,max_visual_error=None):
        self._begin(int(frame));raw=np.asarray(raw,float);anchor=np.asarray(anchor,float)
        if any(int(v)!=v or v<0 for v in (source,target,point,frame)) or target>=frame:
            raise ValueError('Integer point/source/target identities before prediction required')
        row=dict(xy=raw.copy(),delta=np.zeros(2),accepted=False,reason='inactive',
                 source=int(source),target=int(target),point=int(point),prediction=int(frame),
                 raw=raw.copy(),image_xy=np.full(2,np.nan),depth_used=False,
                 cost_visual=0.,cost_image=0.,cost_prior=0.,cost_history=0.,cost_depth=0.)
        self.summary['observation_requests']+=1
        key=(int(point),int(target))
        w=np.asarray(weights,float);projection=np.asarray(projection,float)
        if source>=target:row['reason']='source_or_before_birth'
        elif not np.isfinite(raw).all() or not np.isfinite(projection).all() or not np.isfinite(w).all() or np.any(w<0) or not np.any(w>0):
            row['reason']='inactive_or_invalid_geometry'
        elif key not in self.processed and len(self.processed)>=self.config.max_observations:
            row['reason']='observation_budget';self.summary['observation_budget_skipped']+=1
        else:
            self.processed.add(key)
            chart_key=(int(source),int(target),int(point),*anchor.tolist(),*raw.tolist())
            if chart_key not in self.charts:
                self.summary['image_attempts']+=1
                self.charts[chart_key]=image_evidence(self.image(source),self.image(target),anchor,raw,self.config)
                self.summary['image_supported']+=int(self.charts[chart_key].usable)
            self.charts.move_to_end(chart_key)
            evidence=self.charts[chart_key]
            while len(self.charts)>self.config.chart_cache_entries:self.charts.popitem(last=False)
            if evidence.usable:
                image_delta=evidence.image_xy-raw
                prior=self.history.predict(int(point),int(target),recorded_at=int(frame))
                depth=None
                multiplier=self._depth_multiplier(point,target,raw,frame,birth_weight)*depth_extra_multiplier
                if self.depth is not None and predicted_rho is not None and multiplier>0:
                    rho,precision,valid=self.depth.sample(np.full(len(evidence.candidates),target,int),evidence.candidates)
                    precision=np.minimum(precision,getattr(self.depth,'max_precision',np.inf))
                    depth=dict(rho=rho,precision=precision,valid=valid)
                selection=select_candidate(evidence,projection,w,self.config,depth=depth,
                    predicted_rho=predicted_rho,depth_multiplier=multiplier,prior=prior,max_visual_error=max_visual_error)
                if selection['accepted']:
                    self.history.observe(int(point),int(target),image_delta,recorded_at=int(frame))
                row.update(selection,image_xy=evidence.image_xy.copy(),image_delta=image_delta,
                           fb_px=evidence.fb_px,peak_gap=evidence.peak_gap,
                           history_prior=np.full(2,np.nan) if prior is None else prior,
                           depth_multiplier=multiplier)
            else:row['reason']=evidence.reason
        self.last[key]=row
        if key not in self.audit or not self.audit[key]['accepted']:self.audit[key]=row
        return row

    def raw_associations(self, points, targets, xy, *, frame):
        if frame!=self.prediction:raise ValueError('Stale coordinate-confidence association')
        points=np.asarray(points);targets=np.asarray(targets);xy=np.asarray(xy,float)
        if points.shape!=targets.shape or xy.shape!=(len(points),2):raise ValueError('Association shape mismatch')
        result=xy.copy()
        for i,key in enumerate(zip(points.tolist(),targets.tolist())):
            row=self.last.get(key)
            if row is not None:
                if np.max(np.abs(row['xy']-xy[i]))>1e-3:raise ValueError('Unverified corrected-coordinate association')
                result[i]=row['raw']
        return result

    def uncorrected(self,frame):
        self._begin(int(frame));self.last={}
        self.summary['structure_only_skipped']+=1

    def adjust(self, poses, patches, intrinsics, targets, weights, ii, jj, kk, *, projection, frame, birth_weights=None,depth_multipliers=None):
        import torch
        from temporal_depth import geometry
        if self.index_guard is not None:self.index_guard()
        cpu=lambda x:x.detach().cpu().numpy()
        self._begin(int(frame));self.last={};self.summary['blocks']+=1
        raw=cpu(targets[0]);projections=cpu(projection[0]);w=cpu(weights[0])
        source,destination,points=[cpu(x).astype(int) for x in (ii,jj,kk)]
        mid=patches.shape[-1]//2;anchors=cpu(patches[0,kk,:2,mid,mid])
        rho,_,_,_,good=geometry(poses,patches,intrinsics,ii,jj,kk)
        predicted=cpu(rho);valid=cpu(good)
        births=cpu(birth_weights) if birth_weights is not None else np.zeros(len(raw))
        depth_scale=cpu(depth_multipliers).reshape(-1) if depth_multipliers is not None else np.ones(len(raw))
        output=raw.copy();groups={}
        for i,key in enumerate(zip(points.tolist(),destination.tolist())):groups.setdefault(key,[]).append(i)
        # Stable temporal order is independent of the native scatter/edge order.
        for key,ids in sorted(groups.items(),key=lambda item:(item[0][1],item[0][0])):
            first=ids[0]
            if (not np.all(source[ids]==source[first]) or not np.allclose(raw[ids],raw[first],rtol=0,atol=1e-5)
                    or not np.allclose(projections[ids],projections[first],rtol=0,atol=1e-5)):
                raise ValueError('Conflicting duplicate coordinate factor')
            if not valid[first]:continue
            row=self.correct(anchors[first],raw[first],projections[first],w[ids].sum(0),
                source=int(source[first]),target=int(destination[first]),point=int(points[first]),
                frame=int(frame),predicted_rho=float(predicted[first]),birth_weight=float(births[first]),
                depth_extra_multiplier=float(depth_scale[ids[-1]]) if np.any(w[ids[-1]]>0) else 0.,
                max_visual_error=250.)
            output[ids]=row['xy']
        self.dump()
        return torch.as_tensor(output,device=targets.device,dtype=targets.dtype)[None]

    def dump(self):
        if self.out is None:return
        self.out.mkdir(parents=True,exist_ok=True)
        rows=list(self.audit.values())
        if rows:
            arrays={name:np.asarray([row[key] for row in rows]) for name,key in
                [('point_ids','point'),('source_frames','source'),('target_frames','target'),
                 ('prediction_frames','prediction'),('raw_xy','raw'),('image_xy','image_xy'),
                 ('corrected_xy','xy'),('accepted','accepted'),('reasons','reason')]}
            arrays['schema']=np.array('vio-bench.coordinate.v1')
            path=self.out/f'prediction-{int(self.prediction):06d}.npz';tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**arrays)
            tmp.replace(path)
            (self.out/'latest.json').write_text(json.dumps(clean_json(list(self.last.values())),indent=2,allow_nan=False)+'\n')
        self.summary['latest_reasons']=dict(Counter(row['reason'] for row in self.last.values()))
        self.summary['latest_accepted']=sum(row['accepted'] for row in self.last.values())
        self.summary['first_admitted_accepted']=sum(row['accepted'] for row in rows)
        (self.out/'summary.json').write_text(json.dumps(clean_json(self.summary),indent=2,allow_nan=False)+'\n')


def validate_options(args):
    if not getattr(args,'track_coordinate_config',None):return
    config=load_config(args.track_coordinate_config)
    if config.depth_huber_sigma!=getattr(args,'track_depth_huber_sigma',3.):
        raise ValueError('Coordinate depth_huber_sigma must match the baseline track-depth Huber sigma')
    if (getattr(args,'track_image_refine',False) or getattr(args,'graph_imu_config',None)
            or getattr(args,'graph_gyro_config',None)):
        raise ValueError('Coordinate factor requires standard BA without old refiner/frozen GraphVIO')
    if args.tracker not in ('cotracker3','cached') or args.depth_source!='registered' or args.rgbd_depth_observations!='tracked':
        raise ValueError('Coordinate factor requires CT3/cached registered tracked-depth BA')


def install(slam,args,rows,height,width):
    if not getattr(args,'track_coordinate_config',None):return
    validate_options(args);config=load_config(args.track_coordinate_config)
    def loader(frame):
        import cv2
        if not 0<=frame<len(rows):raise ValueError('Image frame outside selected ASL prefix')
        path=Path(args.asl)/'mav0/cam0/data'/rows[frame][1]
        image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape!=(height,width):raise ValueError('Coordinate image/calibration mismatch: '+str(path))
        return image
    depth=slam.tracked_depth
    factor=CoordinateRuntime(loader,depth,config,out=Path(args.out)/'coordinate_factor',
        confidence_bank=getattr(slam,'track_confidence',None),depth_gate=getattr(depth,'confidence_filter',None))
    def index_guard():
        # The qualified depth/cache contract indexes selected ASL rows directly.
        # Never apply patches/depth from another image after buffer reindexing.
        indices=slam.tstamps_[:slam.n].detach().cpu().numpy()
        if not np.array_equal(indices,np.arange(slam.n)):
            raise ValueError('Native buffer is reindexed: explicit image/depth/cache frame mapping required')
    factor.index_guard=index_guard
    slam.coordinate_factor=factor;depth.coordinate_factor=factor
    slam.frontend_stats['coordinate_factor']=factor.summary
    factor.dump()
