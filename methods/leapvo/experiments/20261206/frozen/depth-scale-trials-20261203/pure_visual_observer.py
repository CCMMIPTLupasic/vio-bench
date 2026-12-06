"""Append current visual pose only; no inertial stream or startup based on IMU."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

class Observer:
    def __init__(self,case,start_time,out):
        self.case=case;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        folder=self.out/'visual';folder.mkdir(exist_ok=True)
        self.fp=(folder/'traj_tum.txt').open('w',buffering=1)
        self.events=(self.out/'events.jsonl').open('w',buffering=1)
        self.ci=np.linalg.inv(np.asarray(case['static_T_imu_cam']))
        self.start=start_time;self.origin=time.perf_counter();self.frames=0;self.emitted=0;self.first=None;self.lag=[]

    def observe(self,frame,t,camera_pair,frame_wall_s,initialized=False):
        T=np.asarray(camera_pair)[-1]
        if self.case['output_frame']!='camera':T=T@self.ci
        elapsed=time.perf_counter()-self.origin;self.lag.append(elapsed-(t-self.start));self.frames+=1
        emit=bool(initialized)
        if emit:
            assert np.isfinite(T).all()
            row=np.r_[t,T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()]
            self.fp.write(' '.join(f'{x:.10f}' for x in row)+'\n');self.emitted+=1
            if self.first is None:self.first=float(t)
        self.events.write(json.dumps(dict(frame=int(frame),timestamp_s=float(t),max_camera_frame_used=int(frame),max_imu_time_used_s=None,IMU_samples_read=0,visual_initialized=emit,emitted=emit,frame_compute_s=frame_wall_s,elapsed_processing_s=elapsed,backlog_against_input_clock_s=self.lag[-1]))+'\n')

    def close(self):
        self.fp.close();self.events.close()
        result=dict(causal=True,as_emitted=True,history_rewritten=False,full_route_optimization=False,future_camera_or_imu_used=False,gyro_used=False,accelerometer_used=False,IMU_samples_read=0,frames=self.frames,emitted_frames=self.emitted,first_emission_sensor_time_s=self.first,startup='native visual initialization only; no 4s gyro gate',max_backlog_s=max(self.lag),last_backlog_s=self.lag[-1],processing_wall_s=time.perf_counter()-self.origin)
        (self.out/'online-summary.json').write_text(json.dumps(result,indent=2));return result
