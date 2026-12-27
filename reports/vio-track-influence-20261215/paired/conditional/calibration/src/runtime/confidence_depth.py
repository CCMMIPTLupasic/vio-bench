"""Coarse CT3 confidence: preserve measurements and gate target depth only.

This score is not a pixel variance, physical depth confidence, or staticness.
No torch import is needed for the bounded NumPy observation bank.
"""
import numpy as np


def requested(args):
    return bool(getattr(args,'record_track_confidence',False) or
                getattr(args,'track_depth_confidence_min',None) is not None or
                getattr(args,'track_depth_confidence_mode','threshold')=='soft')


def validate_options(args):
    if not requested(args):return
    if args.tracker not in ('cotracker3','cached') or args.track_filter!='common':
        raise ValueError('Track confidence requires CoTracker3/cached with common filtering')
    if getattr(args,'track_image_refine',False):
        raise ValueError('Confidence association with image-refined coordinates is not qualified')
    threshold=getattr(args,'track_depth_confidence_min',None)
    mode=getattr(args,'track_depth_confidence_mode','threshold')
    if threshold is not None or mode=='soft':
        ConfidenceBank(0. if threshold is None else threshold,scope=args.track_depth_confidence_scope,
                       mode=mode,power=getattr(args,'track_depth_confidence_power',1.))
        if args.depth_source!='registered' or args.rgbd_depth_observations!='tracked':
            raise ValueError('Confidence depth gate requires registered tracked-depth observations')


def track_cache_identity(identity,args):
    result=dict(identity)
    if requested(args):result['track_confidence']=dict(schema=1,kind='CoTracker3 raw 12px-classifier head')
    return result


def configure_slam(slam,args):
    if not requested(args):return
    threshold=getattr(args,'track_depth_confidence_min',None)
    mode=getattr(args,'track_depth_confidence_mode','threshold');enabled=threshold is not None or mode=='soft'
    bank=ConfidenceBank(0. if threshold is None else threshold,
                        scope=getattr(args,'track_depth_confidence_scope','missing-birth'),
                        mode=mode,power=getattr(args,'track_depth_confidence_power',1.))
    bank.summary['applied_to_depth']=enabled
    slam.track_confidence=bank;slam.frontend_stats['track_confidence']=bank.summary
    if enabled:slam.tracked_depth.confidence_filter=bank


def predict_with_confidence(predictor, video, queries, backward_tracking):
    """Keep the predictor's actual tracks/visibility and expose its hidden head.

    The pinned predictor calls model.forward directly, bypassing PyTorch hooks.
    Restore the exact prior attribute even after an exception. Native inference
    is serial; concurrent calls on this predictor are not supported.
    """
    import torch
    core=predictor.model;original=core.forward;had_override='forward' in core.__dict__
    saved=core.__dict__.get('forward');captured=[]
    def forward(*args,**kwargs):
        output=original(*args,**kwargs)
        if not isinstance(output,(tuple,list)) or len(output)<3 or not torch.is_tensor(output[2]):
            raise ValueError('CoTracker3 raw forward must return separate confidence')
        captured.append(output[2].detach().clone())
        return output
    core.forward=forward
    try:
        tracks,visibility=predictor(video=video,queries=queries,backward_tracking=backward_tracking)
    finally:
        if had_override:core.forward=saved
        else:del core.forward
    batch,times,points=queries.shape[0],video.shape[1],queries.shape[1]
    if len(captured)!=(2 if backward_tracking else 1):
        raise ValueError('Unrecognized predictor raw-call count; confidence alignment is unsafe')
    for array in captured:
        if array.ndim!=3 or tuple(array.shape[:2])!=(batch,times) or array.shape[2]<points:
            raise ValueError('Raw confidence shape does not match the predictor queries')
    confidence=captured[0][:,:,:points].clone()
    qt=queries[:,:,0].long()
    if torch.any(qt<0) or torch.any(qt>=times) or not torch.equal(qt.to(queries.dtype),queries[:,:,0]):
        raise ValueError('Query times must be integer frames inside this window')
    if backward_tracking:
        mask=torch.arange(times,device=queries.device)[None,:,None]<qt[:,None,:]
        confidence=torch.where(mask,captured[1].flip(1)[:,:,:points],confidence)
    # Keep raw query-time scores too; forced query visibility is not confidence.
    if tuple(tracks.shape)!=(batch,times,points,2) or tuple(visibility.shape)!=(batch,times,points):
        raise ValueError('Unrecognized predictor coordinate/visibility output')
    return tracks,visibility,confidence


class ConfidenceBank:
    """Latest score at the exact measured pixel for each (point, target frame).

    Counts are BA-row events, potentially repeated, not independent samples.
    Missing/outdated/pixel-mismatched confidence never becomes confidence=1.
    """
    def __init__(self,min_confidence,*,scope='missing-birth',retain_frames=128,pixel_tolerance=1e-3,mode='threshold',power=1.):
        if not np.isfinite(min_confidence) or not 0<=min_confidence<=1:
            raise ValueError('Confidence threshold must be finite in [0,1]')
        if scope not in ('missing-birth','all') or not isinstance(retain_frames,int) or retain_frames<1:
            raise ValueError('Invalid confidence scope or retention')
        if not np.isfinite(pixel_tolerance) or pixel_tolerance<0:raise ValueError('Invalid pixel tolerance')
        if mode not in ('threshold','soft') or not np.isfinite(power) or power<=0:
            raise ValueError('Confidence mode must be threshold/soft and power positive finite')
        self.mode=mode;self.power=float(power)
        self.threshold=float(min_confidence);self.scope=scope;self.retain_frames=retain_frames
        self.pixel_tolerance=pixel_tolerance;self.frames={};self.prediction=-1
        self.summary=dict(schema=1,min_confidence=self.threshold,scope=scope,retain_frames=retain_frames,mode=mode,power=self.power,
            semantics='CT3 12px-classifier score, not calibrated geometric precision',
            recorded_observations=0,peak_retained_frames=0,candidate_rows=0,gated_rows=0,admitted_rows=0,
            rejected_missing=0,rejected_coordinate_mismatch=0,rejected_invalid=0,rejected_low=0)

    def precision_multipliers(self,scores):
        """Apply after filter_rows: missing scores have already been masked out.

        NaN also denotes ungated birth-depth rows, whose precision stays intact.
        Scale the final robust precision, never the residual/Jacobians or Huber.
        """
        scores=np.asarray(scores);weights=np.ones(scores.shape,dtype=float)
        if self.mode=='soft':
            valid=np.isfinite(scores)&(scores>=0)&(scores<=1)
            weights[valid]=scores[valid]**self.power
        return weights

    def record(self,points,frames,xy,confidence,*,prediction):
        points=np.asarray(points);frames=np.asarray(frames);xy=np.asarray(xy);confidence=np.asarray(confidence)
        if (points.ndim!=1 or frames.ndim!=1 or xy.shape!=(len(frames),len(points),2)
                or confidence.shape!=(len(frames),len(points)) or not np.isfinite(xy).all()
                or len(np.unique(points))!=len(points) or len(np.unique(frames))!=len(frames)):
            raise ValueError('Invalid confidence observation association')
        if (not np.issubdtype(points.dtype,np.integer) or not np.issubdtype(frames.dtype,np.integer)
                or np.any(points<0) or np.any(frames<0) or np.any(frames>prediction) or prediction<self.prediction):
            raise ValueError('Confidence requires past integer point/frame identities')
        self.prediction=int(prediction);oldest=self.prediction-self.retain_frames+1
        for frame in list(self.frames):
            if frame<oldest:del self.frames[frame]
        for j,frame in enumerate(frames):
            if frame<oldest:continue
            bucket=self.frames.setdefault(int(frame),{})
            for i,point in enumerate(points):
                bucket[int(point)]=(xy[j,i].copy(),float(confidence[j,i]),self.prediction)
        self.summary['recorded_observations']+=len(frames)*len(points)
        self.summary['peak_retained_frames']=max(self.summary['peak_retained_frames'],len(self.frames))

    def filter_rows(self,points,frames,xy,candidate,birth_weights,*,frame):
        points=np.asarray(points);frames=np.asarray(frames);xy=np.asarray(xy)
        mask=np.asarray(candidate,dtype=bool).copy();scores=np.full(len(points),np.nan)
        if points.ndim!=1 or frames.shape!=points.shape or mask.shape!=points.shape or xy.shape!=(len(points),2):
            raise ValueError('Invalid depth row association')
        if self.scope=='missing-birth':
            if birth_weights is None or np.asarray(birth_weights).shape!=points.shape:
                raise ValueError('Missing-birth scope requires explicit birth-depth weights')
            birth=np.asarray(birth_weights);eligible=mask&~(np.isfinite(birth)&(birth>0))
        else:eligible=mask.copy()
        self.summary['candidate_rows']+=int(mask.sum());self.summary['gated_rows']+=int(eligible.sum())
        for i in np.flatnonzero(eligible):
            record=self.frames.get(int(frames[i]),{}).get(int(points[i]))
            reason=None
            if record is None or record[2]>frame or frames[i]>frame:reason='missing'
            elif not np.isfinite(xy[i]).all() or np.max(np.abs(record[0]-xy[i]))>self.pixel_tolerance:
                reason='coordinate_mismatch'
            else:
                score=record[1];scores[i]=score
                if not np.isfinite(score) or not 0<=score<=1:reason='invalid'
                elif score<self.threshold:reason='low'
            if reason:
                mask[i]=False;self.summary['rejected_'+reason]+=1
        self.summary['admitted_rows']+=int((mask&eligible).sum())
        return mask,scores
