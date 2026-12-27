"""Opt-in integration with the unchanged pinned LEAP call/edge lifecycle.

All frames, source points and stereo priors remain. Cheap KLT tracks populate
the same temporal graph; current metric PnP poses fill frames between sparse BA.
No asynchronous map handoff, accelerometer factor or GT in this first version.
"""
from dataclasses import asdict
from pathlib import Path
import json,time
import numpy as np
from fast_front import FastConfig,TrackBank,RefreshSchedule,camera_matrix,metric_pose,pose_matrix,pose_vector


class FastFrontend:
    def __init__(self,slam,torch,mode,intrinsics,T_camera_body,out,*,config=FastConfig(),gyro_stream=None):
        if mode not in ('off','visual','gyro'):raise ValueError('Unknown fast frontend mode')
        if mode=='gyro' and gyro_stream is None:raise ValueError('Gyro mode needs explicit stream')
        if (slam.S_slam!=config.window or slam.kf_stride!=2
                or int(slam.cfg.slam.num_init)!=config.warm_frames):
            raise ValueError('Unsupported temporal graph/window/initialization')
        self.slam,self.torch,self.mode=slam,torch,mode;self.config=config
        self.K=camera_matrix(intrinsics);self.T_camera_body=np.asarray(T_camera_body,float)
        self.bank=TrackBank(self.K,config);self.schedule=RefreshSchedule(config)
        self.gyro=gyro_stream;self.out=Path(out);self.image=None;self.time=None;self.previous_time=None
        self.pose_report={};self.frame=-1;self._manual=False
        self.counts=dict(frames=0,heavy_calls=0,klt_window_calls=0,BA_calls=0,BA_skipped=0,
                         pnp_ok=0,pnp_failed=0,manual_fallback_calls=0,gyro_seed_frames=0,gyro_initializing_frames=0,
                         klt_and_pnp_s=0.,refresh_postprocess_s=0.)
        self.trace=(self.out/'fast_front_frames.jsonl').open('w')
        self.online=(self.out/'online_traj_tum.txt').open('w')
        if mode!='off':self.install()

    @staticmethod
    def cpu(x):return x.detach().cpu().numpy()

    def begin_frame(self,frame,timestamp,image):
        if frame!=self.frame+1:raise ValueError('Fast frontend must see every camera frame')
        self.previous_time=self.time;self.frame=frame;self.time=float(timestamp);self.image=np.asarray(image)
        self.schedule.begin(frame);self.pose_report=dict(ok=False,reason='initialization' if frame<self.config.warm_frames else 'not_attempted')

    def install(self):
        slam=self.slam;torch=self.torch
        original_init=slam.init_motion;original_tracks=slam._compute_sparse_tracks;self.original_update=slam.update

        def init_motion():
            original_init()
            n=int(slam.n)
            if n!=self.frame:raise ValueError('Input and LEAP source-frame counters disagree')
            start=time.perf_counter();guess=np.eye(4);R=np.eye(3)
            previous_pose=None
            if n:
                previous_pose=pose_matrix(self.cpu(slam.poses_[n-1]))
                guessed_pose=pose_matrix(self.cpu(slam.poses_[n]));guess=guessed_pose@np.linalg.inv(previous_pose)
                R=guess[:3,:3]
                if self.mode=='gyro':
                    measured=self.gyro.relative(self.previous_time,self.time)
                    if measured is None:self.counts['gyro_initializing_frames']+=1
                    else:R=measured;guess=guess.copy();guess[:3,:3]=R;self.counts['gyro_seed_frames']+=1
            self.bank.advance(n,self.image,R)
            xy=self.cpu(slam.patches_[n,:,:2,slam.P//2,slam.P//2])
            valid=self.cpu(slam.frontend_query_valid[n]).astype(bool)
            self.bank.birth(n,xy,valid)
            if n>=self.config.warm_frames and slam.is_initialized:
                previous_xy=self.cpu(slam.patches_[n-1,:,:2,slam.P//2,slam.P//2])
                rho=self.cpu(slam.patches_[n-1,:,2,slam.P//2,slam.P//2])
                seen_xy,seen=self.bank.sources[n-1]['history'][n]
                stereo=self.cpu(slam.dprior_w_[(n-1)*slam.M:n*slam.M])>0
                T,report=metric_pose(previous_xy,rho,seen_xy,seen&stereo,self.K,guess,self.image.shape,self.config,n)
                self.pose_report=report
                if report['ok']:
                    slam.poses_[n]=torch.as_tensor(pose_vector(T@previous_pose),device=slam.poses_.device,dtype=slam.poses_.dtype)
                    self.counts['pnp_ok']+=1
                else:
                    self.counts['pnp_failed']+=1;self.schedule.force=True
            self.counts['klt_and_pnp_s']+=time.perf_counter()-start

        def compute_tracks(video,queries):
            n=int(slam.n);real=len(slam.local_window);start=n-real
            if self.schedule.need_heavy():
                tracks,vis,stats=original_tracks(video=video,queries=queries)
                before=time.perf_counter()
                self.bank.seed(start,self.cpu(queries)[0],self.cpu(tracks)[0,:real],self.cpu(vis)[0,:real],slam.M)
                self.counts['refresh_postprocess_s']+=time.perf_counter()-before
                self.schedule.mark_heavy();self.counts['heavy_calls']+=1
                return tracks,vis,stats
            q=self.cpu(queries)[0];sources=start+np.rint(q[:,0]).astype(int);slots=np.arange(len(q))%slam.M
            # Detect unintended changes of slot identity instead of guessing nearest points.
            for source in np.unique(sources):
                ix=np.flatnonzero(sources==source)
                if not np.allclose(self.bank.sources[source]['xy'][slots[ix]],q[ix,1:],atol=1e-4,rtol=0):
                    raise ValueError('KLT query/source mismatch')
            tracks,valid=self.bank.tracks(start,video.shape[1],sources,slots)
            self.counts['klt_window_calls']+=1
            return (torch.as_tensor(tracks[None],device=video.device,dtype=torch.float32),
                    torch.as_tensor(valid[None],device=video.device,dtype=torch.float32),{})

        def update():
            if self.schedule.allow_ba():
                self.original_update();self.counts['BA_calls']+=1
            else:self.counts['BA_skipped']+=1

        slam.init_motion=init_motion;slam._compute_sparse_tracks=compute_tracks;slam.update=update

    def finish_frame(self):
        slam=self.slam
        if self.mode!='off' and self.schedule.manual_refresh():
            # A loss on an intermediate parity must trigger a current-frame
            # measurement, rather than pretend an inertial prediction is visual.
            slam.append_factors(*slam._LEAPVO__edges())
            slam.predict_target()
            self.original_update();self.counts['BA_calls']+=1
            slam.keyframe();self.counts['manual_fallback_calls']+=1
        Tcw=pose_matrix(self.cpu(slam.poses_[slam.n-1]));Twb=np.linalg.inv(Tcw)@self.T_camera_body
        vec=pose_vector(Twb);self.online.write(f'{self.time:.9f} '+' '.join(f'{v:.12g}' for v in vec)+'\n')
        if self.mode=='off':
            self.counts['heavy_calls']=int(slam.frontend_stats['tracker_calls'])
            n=int(slam.n);self.counts['BA_calls']=12+max(0,n-self.config.warm_frames) if n>=self.config.warm_frames else 0
        self.counts['frames']+=1
        row=dict(frame=self.frame,timestamp=self.time,mode=self.mode,pnp=self.pose_report,
                 heavy_this_frame=self.schedule.heavy_this_frame if self.mode!='off' else None,
                 last_heavy_frame=self.schedule.last_heavy if self.mode!='off' else None,
                 visual_pose_this_frame=bool((self.mode=='off' and self.frame%2==0)
                                            or self.pose_report.get('ok') or self.schedule.heavy_this_frame),
                 counts=self.counts.copy())
        self.trace.write(json.dumps(row)+'\n')

    def close(self):
        self.trace.close();self.online.close()
        result=dict(mode=self.mode,config=asdict(self.config),counts=self.counts,
                    gyro_bias=self.gyro.bias.tolist() if self.gyro else None,
                    gyro_bias_available_after=self.gyro.available_after if self.gyro else None,
                    implementation='synchronous gyro/KLT/PnP, sparse CT3/BA; all source/stereo frames retained',
                    accelerometer_used=False,GT_used=False)
        (self.out/'fast_front_stats.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
