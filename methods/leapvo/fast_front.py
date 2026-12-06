"""CPU building blocks for an experimental gyro-seeded KLT/PnP frontend.

No GT, accelerometer scale, neural inference or persistent world pose here.
Relative transforms map previous camera coordinates into current coordinates.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def camera_matrix(values):
    fx,fy,cx,cy=map(float,values)
    if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0:
        raise ValueError('Invalid camera intrinsics')
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])


def pose_matrix(vector):
    v=np.asarray(vector,float)
    if v.shape!=(7,) or not np.isfinite(v).all():raise ValueError('Expected finite xyzw pose')
    out=np.eye(4);out[:3,:3]=Rotation.from_quat(v[3:]).as_matrix();out[:3,3]=v[:3]
    return out


def pose_vector(matrix):
    m=np.asarray(matrix,float)
    if m.shape!=(4,4) or not np.isfinite(m).all():raise ValueError('Invalid SE3')
    return np.r_[m[:3,3],Rotation.from_matrix(m[:3,:3]).as_quat()]


class GyroIntervals:
    """Causal zero-order-hold integration; no samples after the camera timestamp.

    The bias calibration may use a configured initial interval; deltas are not
    exposed before that interval has ended. Camera-IMU time offset is explicit.
    """
    def __init__(self,times,rates,R_camera_body,*,bias_seconds=2.,max_gap_s=.05,time_offset_s=0.):
        self.t=np.asarray(times,float)+float(time_offset_s);self.w=np.asarray(rates,float)
        self.R=np.asarray(R_camera_body,float);self.max_gap=float(max_gap_s)
        if (self.t.ndim!=1 or len(self.t)<2 or self.w.shape!=(len(self.t),3)
                or not np.isfinite(self.t).all() or not np.isfinite(self.w).all()
                or np.any(np.diff(self.t)<=0) or self.R.shape!=(3,3)
                or not np.allclose(self.R.T@self.R,np.eye(3),atol=1e-5)
                or np.linalg.det(self.R)<.999 or not np.isfinite(self.max_gap) or self.max_gap<=0
                or not np.isfinite(bias_seconds) or bias_seconds<0):
            raise ValueError('Invalid gyro stream/configuration')
        self.available_after=self.t[0]+bias_seconds
        init=self.t<=self.available_after
        if bias_seconds and (init.sum()<2 or self.t[-1]<self.available_after):
            raise ValueError('Insufficient initial gyro calibration interval')
        self.bias=self.w[init].mean(0) if bias_seconds else np.zeros(3)
        self.initial_std=self.w[init].std(0)

    def relative(self,start,end):
        start,end=float(start),float(end)
        if not np.isfinite([start,end]).all() or end<=start:
            raise ValueError('Invalid camera interval')
        if start<self.t[0] or end>self.t[-1]:raise ValueError('IMU does not bracket camera interval')
        if start<self.available_after:return None
        knots=np.r_[start,self.t[(self.t>start)&(self.t<end)],end]
        ids=np.searchsorted(self.t,knots[:-1],side='right')-1
        if np.any(knots[1:]-self.t[ids]>self.max_gap*(1+1e-9)):
            raise ValueError('IMU gap exceeds configured maximum')
        old_from_new=np.eye(3)
        for dt,i in zip(np.diff(knots),ids):
            old_from_new=old_from_new@Rotation.from_rotvec((self.w[i]-self.bias)*dt).as_matrix()
        return self.R@old_from_new.T@self.R.T


@dataclass(frozen=True)
class FastConfig:
    period:int=6
    warm_frames:int=8
    window:int=12
    lk_window:int=21
    lk_levels:int=3
    lk_iterations:int=20
    forward_backward_px:float=1.
    pnp_reprojection_px:float=3.
    min_inliers:int=12
    min_inlier_fraction:float=.5
    max_median_reprojection_px:float=2.
    min_grid_cells:int=4
    seed:int=0


def rotated_pixels(xy,K,R):
    xy=np.asarray(xy,float);r=np.asarray(R,float)
    rays=np.c_[xy,np.ones(len(xy))]@np.linalg.inv(K).T
    q=rays@r.T@K.T;good=np.isfinite(q).all(1)&(q[:,2]>1e-6)
    out=xy.copy();out[good]=q[good,:2]/q[good,2:]
    return out.astype(np.float32),good


def track_pair(previous,current,xy,K,R,config):
    import cv2
    a=np.asarray(previous);b=np.asarray(current);p=np.asarray(xy,np.float32)
    if a.ndim!=2 or b.shape!=a.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError('KLT expects matching grayscale uint8 images')
    if not len(p):return p.copy(),np.zeros(0,bool)
    initial,seed_valid=rotated_pixels(p,K,R)
    options=dict(winSize=(config.lk_window,config.lk_window),maxLevel=config.lk_levels,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,config.lk_iterations,.01),
                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
    q,status,_=cv2.calcOpticalFlowPyrLK(a,b,p.reshape(-1,1,2),initial.reshape(-1,1,2).copy(),**options)
    if q is None:return p.copy(),np.zeros(len(p),bool)
    # Invalid outputs must never be passed as NaN into the reverse LK kernel.
    finite=np.isfinite(q.reshape(-1,2)).all(1)
    q[~finite]=p.reshape(-1,1,2)[~finite]
    back,back_status,_=cv2.calcOpticalFlowPyrLK(b,a,q,p.reshape(-1,1,2).copy(),**options)
    if back is None:return p.copy(),np.zeros(len(p),bool)
    q=q.reshape(-1,2);back=back.reshape(-1,2);height,width=a.shape
    valid=(seed_valid&finite&status.ravel().astype(bool)&back_status.ravel().astype(bool)
           &np.isfinite(back).all(1)&(np.linalg.norm(back-p,axis=1)<=config.forward_backward_px)
           &(q[:,0]>=2)&(q[:,0]<width-2)&(q[:,1]>=2)&(q[:,1]<height-2))
    return q,valid


def metric_pose(xy,rho,observed,valid,K,guess,shape,config,frame):
    """3D in previous camera -> current pixels; rotation remains visually free."""
    import cv2
    xy=np.asarray(xy,float);rho=np.asarray(rho,float);observed=np.asarray(observed,float)
    valid=np.asarray(valid,bool)&np.isfinite(rho)&(rho>0)&np.isfinite(observed).all(1)
    slots=np.flatnonzero(valid)
    report=dict(ok=False,candidates=len(slots),inliers=0,reason='too_few_stereo_tracks')
    if len(slots)<config.min_inliers:return None,report
    points=(np.c_[xy[slots],np.ones(len(slots))]@np.linalg.inv(K).T)/rho[slots,None]
    target=np.ascontiguousarray(observed[slots]);points=np.ascontiguousarray(points)
    initial=np.asarray(guess,float)
    cv2.setRNGSeed(int((config.seed+frame)%2147483647))
    try:
        ok,rv,tv,ids=cv2.solvePnPRansac(points,target,K,None,
            rvec=Rotation.from_matrix(initial[:3,:3]).as_rotvec().reshape(3,1),
            tvec=initial[:3,3].copy().reshape(3,1),useExtrinsicGuess=True,
            iterationsCount=100,reprojectionError=config.pnp_reprojection_px,confidence=.999,
            flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        report['reason']='pnp_degenerate';return None,report
    if not ok or ids is None:report['reason']='pnp_failed';return None,report
    ids=ids.ravel();report['inliers']=len(ids)
    if len(ids)<config.min_inliers or len(ids)/len(slots)<config.min_inlier_fraction:
        report['reason']='too_few_pnp_inliers';return None,report
    try:rv,tv=cv2.solvePnPRefineLM(points[ids],target[ids],K,None,rv,tv)
    except cv2.error:
        report['reason']='pnp_refinement_failed';return None,report
    R=cv2.Rodrigues(rv)[0];translation=tv.ravel();projected=cv2.projectPoints(points[ids],rv,tv,K,None)[0].reshape(-1,2)
    error=np.linalg.norm(projected-target[ids],axis=1);height,width=shape
    cells=np.floor(target[ids]/np.array([width,height])*4).clip(0,3).astype(int)
    occupied=len(np.unique(cells,axis=0));positive=np.all((points[ids]@R.T+translation)[:,2]>0)
    report.update(median_reprojection_px=float(np.median(error)),grid_cells=occupied)
    if (not np.isfinite(R).all() or not np.isfinite(translation).all() or not positive
            or report['median_reprojection_px']>config.max_median_reprojection_px
            or occupied<config.min_grid_cells):
        report['reason']='bad_pnp_geometry';return None,report
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=translation
    report.update(ok=True,reason='visual_pnp');return T,report


class TrackBank:
    """Explicit (source-frame,slot) identities; only observed history is visible."""
    def __init__(self,K,config):
        self.K=K;self.config=config;self.sources={};self.previous=None;self.frame=-1

    def advance(self,frame,image,R):
        if frame!=self.frame+1:raise ValueError('Every input frame must be processed in order')
        if self.previous is not None:
            keys=[];values=[]
            for source,record in self.sources.items():
                old,valid=record['history'][self.frame]
                slots=np.flatnonzero(valid);keys.extend((source,int(i)) for i in slots);values.extend(old[slots])
                record['history'][frame]=(old.copy(),np.zeros_like(valid))
            if keys:
                tracked,good=track_pair(self.previous,image,np.asarray(values),self.K,R,self.config)
                for j,(source,slot) in enumerate(keys):
                    xy,valid=self.sources[source]['history'][frame];xy[slot]=tracked[j];valid[slot]=good[j]
        self.frame=frame;self.previous=np.asarray(image).copy()
        cutoff=frame-self.config.window+1
        for source in list(self.sources):
            if source<cutoff:del self.sources[source];continue
            history=self.sources[source]['history']
            for old in list(history):
                if old<cutoff:del history[old]

    def birth(self,frame,xy,valid):
        if frame!=self.frame or frame in self.sources:raise ValueError('Invalid source birth')
        xy=np.asarray(xy,np.float32);valid=np.asarray(valid,bool)
        self.sources[frame]=dict(xy=xy.copy(),history={frame:(xy.copy(),valid.copy())})

    def tracks(self,start,length,sources,slots):
        sources=np.asarray(sources,int);slots=np.asarray(slots,int)
        xy=np.zeros((length,len(sources),2),np.float32);vis=np.zeros((length,len(sources)),bool)
        for j,(source,slot) in enumerate(zip(sources,slots)):
            if source not in self.sources:raise ValueError('Query source is not in active bank')
            record=self.sources[source];xy[:,j]=record['xy'][slot]
            for t in range(length):
                if start+t in record['history']:
                    p,v=record['history'][start+t];xy[t,j]=p[slot];vis[t,j]=v[slot]
        return xy,vis

    def seed(self,start,queries,tracks,visibility,count):
        """Refresh from a model that saw only the current, already available window."""
        q=np.asarray(queries);pred=np.asarray(tracks);seen=np.asarray(visibility)>.9
        for j,query in enumerate(q):
            source=start+int(round(query[0]));slot=j%count
            record=self.sources[source]
            if not np.allclose(record['xy'][slot],query[1:],atol=1e-4,rtol=0):
                raise ValueError('Model query no longer matches source-frame/slot')
            for t in range(len(pred)):
                frame=start+t
                if frame>self.frame:break
                if frame not in record['history']:
                    record['history'][frame]=(record['xy'].copy(),np.zeros(count,bool))
                xy,valid=record['history'][frame];xy[slot]=pred[t,j];valid[slot]=seen[t,j]


class RefreshSchedule:
    def __init__(self,config):
        if not 2<=config.period<=12:raise ValueError('Heavy period must be2..12 input frames')
        self.config=config;self.last_heavy=None;self.frame=-1;self.heavy_this_frame=False;self.force=False
    def begin(self,frame):
        self.frame=frame;self.heavy_this_frame=False;self.force=False
    def need_heavy(self):
        return (self.frame<self.config.warm_frames or self.force or self.last_heavy is None
                or self.frame-self.last_heavy>=self.config.period)
    def mark_heavy(self):self.last_heavy=self.frame;self.heavy_this_frame=True
    def allow_ba(self):return self.frame<self.config.warm_frames or self.heavy_this_frame
    def manual_refresh(self):return self.frame>=self.config.warm_frames and self.need_heavy() and not self.heavy_this_frame
