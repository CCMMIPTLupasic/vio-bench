"""Standard native stereo/projection BA with the shared native AHRS/bias graph."""
import json
import numpy as np
from gyro_bias_graph import GyroVisualGraph


def native_stereo_factor(pose,point,K,Tbc,xy,weights,rho,precision):
    """Encode measured (u,v,inverseZ) exactly as correlated virtual stereo.

    The virtual fB=1 is just a linear change of residual coordinates. The
    covariance carries its correlation; this invents no right-image data.
    """
    import gtsam as g
    fx,fy,cx,cy=K;fb=1.
    A=np.array([[1.,0,0],[1,0,-fb],[0,1,0]])
    covariance=A@np.diag([1/weights[0],1/weights[1],1/precision])@A.T
    noise=g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(3.),g.noiseModel.Gaussian.Covariance(covariance))
    return g.GenericStereoFactor3D(g.StereoPoint2(float(xy[0]),float(xy[0]-fb*rho),float(xy[1])),noise,pose,point,g.Cal3_S2Stereo(fx,fy,0.,cx,cy,fb/fx),False,False,g.Pose3(Tbc))


class NativeStereoGyroGraph(GyroVisualGraph):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.source_sigma=float(self.config.get('source_pixel_sigma',1.5))
        self.point_first_frame={}
        if not np.isfinite(self.source_sigma) or self.source_sigma<=0:raise ValueError('Positive source pixel sigma required')
        self.summary.update(visual_factor_backend='native C++ GenericStereoFactor3D / GenericProjectionFactorCal3_S2',source_bearings_fixed=False,source_pixel_sigma=self.source_sigma,landmark_state='world Point3',stereo_robust_loss='Huber3 on joint whitened(u,v,rho); correlated virtual stereo',factor_lifetime='First accepted point/frame once, source pixel once; no repeated tracker revisions')

    def measurement(self,i,pid,K,xy,weights,rho=None,precision=None):
        g=self.g;x=self.key('x',i);l=self.key('l',pid)
        if rho is not None:
            return native_stereo_factor(x,l,K,self.Tbc,xy,weights,rho,precision)
        fx,fy,cx,cy=K
        noise=g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(3.),g.noiseModel.Diagonal.Sigmas(1/np.sqrt(weights)))
        return g.GenericProjectionFactorCal3_S2(np.asarray(xy,float),noise,x,l,g.Cal3_S2(fx,fy,0.,cx,cy),False,False,g.Pose3(self.Tbc))

    def check_estimate(self,values):
        limits=super().check_estimate(values)
        for l in values.keys():
            symbol=self.g.Symbol(l)
            if symbol.chr()!=ord('l'):continue
            i,_=self.points[symbol.index()];x=self.key('x',i)
            if not values.exists(x):continue
            T=values.atPose3(x).matrix()@self.Tbc
            if (T[:3,:3].T@(values.atPoint3(l)-T[:3,3]))[2]<=0:
                raise FloatingPointError('Accepted landmark behind its source camera')
        return limits

    def ingest(self,Tcw,patch,K,xy,weight,src,dst,point,slam):
        if self.failed:raise RuntimeError('Graph failed; reinitialize')
        g=self.g;n=len(Tcw);now=float(self.times[n-1]-self.origin);new=g.Values();factors=g.NonlinearFactorGraph();stamps={};active=set(self.estimate.keys());Twb=[np.linalg.inv(T)@self.Tcb for T in Tcw]
        self.add_states(n,Twb,new,factors,stamps,active,now)
        br=slam.dprior_.detach().cpu().numpy();bw=slam.dprior_w_.detach().cpu().numpy()
        measured,precision,available=slam.tracked_depth.sample(dst,xy)
        for k in range(len(point)):
            i,j,pid=int(src[k]),int(dst[k]),int(point[k]);obs=(pid,j)
            if i==j or obs in self.seen or not np.isfinite(weight[k]).all() or not (weight[k]>0).all():continue
            xi,xj,l=self.key('x',i),self.key('x',j),self.key('l',pid)
            if xi not in active or xj not in active:continue
            if pid not in self.points:
                source_ok=bool(np.isfinite([br[pid],bw[pid]]).all() and br[pid]>0 and bw[pid]>0)
                if not source_ok and not available[k]:continue
                born=i if source_ok else j;uv=patch[pid,:2] if source_ok else xy[k];rho=br[pid] if source_ok else measured[k]
                fx,fy,cx,cy=K[born];local=np.array([(uv[0]-cx)/fx,(uv[1]-cy)/fy,1.])/rho
                pose=(new if new.exists(self.key('x',born)) else self.estimate).atPose3(self.key('x',born)).matrix()@self.Tbc
                world=pose[:3,:3]@local+pose[:3,3]
                source_pose=(new if new.exists(xi) else self.estimate).atPose3(xi).matrix()@self.Tbc
                if (source_pose[:3,:3].T@(world-source_pose[:3,3]))[2]<=1e-4:self.summary['invalid_seed_skipped']+=1;continue
                new.insertPoint3(l,world);active.add(l);self.points[pid]=(i,np.asarray(patch[pid,:2]).copy());self.point_first_frame[pid]=min(i,j);self.summary['source_seeds' if source_ok else 'target_seeds']+=1
                factors.add(self.measurement(i,pid,K[i],patch[pid,:2],np.full(2,1/self.source_sigma**2),float(br[pid]) if source_ok else None,float(bw[pid]) if source_ok else None))
                self.summary['visual_factors']+=1;self.summary['depth_factors']+=int(source_ok)
            if l not in active:continue
            ok=bool(available[k]);factors.add(self.measurement(j,pid,K[j],xy[k],weight[k],float(measured[k]) if ok else None,min(float(precision[k]),1e6) if ok else None))
            self.summary['visual_factors']+=1;self.summary['depth_factors']+=int(ok)
            self.point_first_frame[pid]=min(self.point_first_frame[pid],j)
            # A visual factor never links an older camera to a newer point.
            # Eliminate all its landmarks along with the expired camera, so
            # the Gaussian prior stays on camera/bias states, not a dense map.
            stamps[l]=float(self.times[self.point_first_frame[pid]]-self.origin)
            self.seen.add(obs);self.measurements[obs]=np.asarray(xy[k]).copy()
        before=len(active)
        try:self.estimate=self.checked_update(factors,new,stamps)
        except Exception:self.failed=True;raise
        self.summary.update(updates=self.summary['updates']+1,active_keys=len(self.estimate.keys()),marginalized_keys=self.summary['marginalized_keys']+before-len(self.estimate.keys()),time_s=now)
        self.measurements={obs:uv for obs,uv in self.measurements.items() if self.estimate.exists(self.key('l',obs[0])) and self.estimate.exists(self.key('x',obs[1]))}
        self.pose_updates={}
        for key in self.estimate.keys():
            symbol=g.Symbol(key)
            if symbol.chr()==ord('x'):
                k=symbol.index();T=self.estimate.atPose3(key).matrix();self.archive[k]=T;self.pose_updates[k]=T
        self.summarize_states(n)
        graph=self.smoother.getFactors();prior_points=set()
        for k in range(graph.size()):
            factor=graph.at(k)
            if factor is not None and type(factor).__name__=='LinearContainerFactor':
                prior_points.update(key for key in factor.keys() if g.Symbol(key).chr()==ord('l'))
        if prior_points:raise AssertionError('Landmark lifetime invariant: marginal prior contains live points')
        self.summary.update(landmark_lifetime='Earliest source/target observation; poses keep acquisition timestamps',marginal_prior_landmarks=0)
        with (self.out/'graph_imu_iterations.jsonl').open('a') as f:f.write(json.dumps(self.summary)+'\n')

    def update(self,poses,patches,intrinsics,targets,weights,ii,jj,kk,slam):
        import torch
        data,updated=super().update(poses,patches,intrinsics,targets,weights,ii,jj,kk,slam)
        if not self.points:return data,updated
        ids=[];rhos=[]
        for pid in np.unique(kk.detach().cpu().numpy().astype(int)):
            key=self.key('l',pid)
            if not self.estimate.exists(key):continue
            i,_=self.points[pid];x=self.key('x',i)
            if not self.estimate.exists(x):continue
            T=self.estimate.atPose3(x).matrix()@self.Tbc;local=T[:3,:3].T@(self.estimate.atPoint3(key)-T[:3,3])
            if local[2]<=0:raise FloatingPointError('Cannot export landmark behind source')
            ids.append(pid);rhos.append(1/local[2])
        if ids:updated[0,ids,2,:,:]=torch.as_tensor(rhos,device=updated.device,dtype=updated.dtype)[:,None,None]
        return data,updated
